// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "plan.h"
#include <cstring>
#include "../op_kernel/scan_layout.h"
#include "../op_kernel/prepare_split.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace FlashKdaCp::Host {
namespace {
constexpr int Chunk = 64;
constexpr int MainTiles = 128;
constexpr int SpareTiles = 32;
constexpr int DirectTiles = MainTiles + SpareTiles;
constexpr int BankRows = SpareTiles * (3 * Chunk + Chunk / 2 + 2);

using Work = int64_t;
namespace W = TileWork;
static_assert(Chunk == W::Chunk);
constexpr int BankWork = 3 * W::D + 1 + 1; // W,U,Kg,Aqk,decay (rounded)

int Tiles(int length) { return length / Chunk + (length % Chunk != 0); }

struct Piece {
    int begin;
    int end;
    int first;
    int last;
    int Length() const { return end - begin; }
};
struct Chain {
    int first;
    int last;
    int index; // first piece in the first rank; subsequent pieces start at index zero
};
using Pieces = std::vector<Piece>;
struct Partition {
    std::vector<Pieces> parts;
    std::vector<Chain> chains;
    bool aligned = true;
};

bool PartitionSequences(int world, const FlashKdaCpShape &shape, Partition &p)
{
    const int n = shape.tokens;
    const auto *edges = shape.cuSeqlens;
    const int count = shape.boundaryCount;
    const int64_t total = int64_t(world) * n;
    if (!edges || n < 1 || count < 2 || count > world * MaxSegments + 1 ||
        (shape.heads < 24 || shape.heads > 128 || shape.heads % 8 != 0) ||
        edges[0] != 0 || edges[count - 1] != total) {
        return false;
    }
    p.parts.resize(world);
    for (int i = 1; i < count; ++i) {
        if (edges[i] <= edges[i - 1] || edges[i] > total) return false;
        const int64_t lo = edges[i - 1];
        const int64_t hi = edges[i];
        const int first = static_cast<int>(lo / n);
        const int last = static_cast<int>((hi - 1) / n);
        p.chains.push_back({first, last, static_cast<int>(p.parts[first].size())});
        for (int r = first; r <= last; ++r) {
            if (p.parts[r].size() >= MaxSegments) return false;
            // Narrow only after intersecting with this rank's [base, base + n).
            const int64_t base = int64_t(r) * n;
            const int begin = static_cast<int>(std::max(lo, base) - base);
            const int end = static_cast<int>(std::min(hi, base + n) - base);
            p.parts[r].push_back({begin, end, first, last});
            p.aligned &= (end - begin) % (2 * Chunk) == 0;
        }
    }
    return true;
}

// An independent outgoing piece may run before a terminal receive.
// Use this very same order for prediction and for the device descriptors.
const Piece &Ordered(const Pieces &parts, int rank, int i, int route, bool localFirst)
{
    const int count = static_cast<int>(parts.size());
    if (count > 1 && route != FLASH_KDA_CP_SCAN) {
        if (parts.back().last > rank) {
            i = i == 0 ? count - 1 : i - 1;
        } else if (localFirst && parts.front().first < rank) {
            i = (i + 1) % count;
        }
    }
    return parts[i];
}

struct Progress {
    Work end = 0;
    int cursor = 0;
    bool pending = false;
};

// One wave of a compiled MIX specialization. A helper serves a contiguous
// fan of owners. The last wave may leave part of that fan idle.
struct Wave {
    int primary;
    int heads;
    int first;
    int owners;
    PrepPolicy policy;
    int Groups;
    int Helpers() const { return Groups - primary; }
    int Fan() const { return Helpers() ? std::min(owners, (primary + Helpers() - 1) / Helpers()) : 0; }
    PrepSplit Split(int length, PrepUse use, bool bank = false) const
    {
        return SplitPrepare(length, heads, primary, Helpers(), use, bank, Chunk, SpareTiles, policy);
    }
};

Work HelperReady(const Wave &wave, int tail, int unit)
{
    const int fan = wave.Fan();
    if (!fan || !tail) return 0;
    return (Work(fan) * tail + 2 * (fan - 1)) * unit;
}

// Direct sends an unpaired Prepare window through one AIV. Complete
// chunk pairs in PrepareOwner can instead run on both AIVs. Count the
// serialized work in chunk equivalents, with 16-row Cube granularity.
int UnpairedWork(int span)
{
    if (span % (2 * Chunk) == 0) return 0;
    const int rows = span / (2 * Chunk) * (2 * Chunk) + ResidualRows(span, Chunk);
    // A standalone full chunk already requires one issue. Count only
    // the complete pairs that lose parallelism and the short final job.
    const int extra = span % Chunk ? std::max(0, 2 * rows - Tiles(span) * Chunk) : rows - Chunk;
    return (extra * W::Prepare + Chunk - 1) / Chunk;
}

void DirectPiece(Progress &r, Progress *prev, int length, const Wave &wave, int route, bool refine)
{
    const bool pair = route == FLASH_KDA_CP_PAIRED;
    const bool columns = route == FLASH_KDA_CP_COLUMNS;
    const int width = DirectTiles * Chunk / (pair ? 2 : 1);
    const int lanes = pair ? 2 : 1;
    const int unit = lanes * W::Prepare;
    // Each V half consumes the same W/Kg/Qg/Aqk. Account for the
    // union of the two read sets for the shared reads.
    // Paired alternates two complete contractions and overlaps writes.
    constexpr int pairStep = std::max({W::Products + W::D, W::Shared + W::D + W::H,
                                       W::State + W::D, W::Update});
    const auto use = pair ? PrepUse::Pair : columns ? PrepUse::Columns : PrepUse::Direct;
    // Only the first window waits for the predecessor. Every subsequent
    // full window has the same incremental cost, including the helper join.
    for (int pos = 0; pos < length;) {
        const Work before = r.end;
        const int left = length - pos;
        const int span = pair ? PairSpan(left, width, Chunk) : std::min(width, left);
        // A full run leaves one complete window for balancing with a residual.
        const int reserve = pair && left % width ? 1 : 0;
        const int repeats = pos && span == width ? std::max(1, left / width - reserve) : 1;
        // Lower bound on the reusable set (W, Kg, Qg, Aqk and U).
        // CANN's 24-core A3 platform descriptors report 192 MiB L2.
        // Beyond capacity charge both columns for shared reads and use
        // the full paired traffic. Partial waves count active heads only.
        constexpr int l2Tiles = 192 * 1024 * 1024 / W::BytesPerTile;
        const int live = lanes * wave.owners * Tiles(span) * (W::Shared + W::D);
        constexpr int reads = 2 * W::Shared + W::D + W::H;
        // The first half-width delta must retire before that side can
        // advance again. The other side overlaps its state update.
        constexpr int dependent = reads + W::State / 2;
        const int columnStep = live <= l2Tiles ? std::max(W::SharedColumns, dependent) : W::Columns;
        const int paired = live <= l2Tiles ? 2 * pairStep : W::Pair;
        int finish = columns ? columnStep : pair ? paired : W::Direct;
        const int helpers = wave.Helpers();
        const bool cyclic = pair || (columns && wave.primary != 2 * helpers);
        const int fan = cyclic && helpers ? (wave.owners + helpers - 1) / helpers : wave.Fan();
        const int suffix = cyclic && helpers ?
            SplitPrepare(span, wave.heads, fan * helpers, helpers, use, false, Chunk, SpareTiles, wave.policy).tail :
            wave.Split(span, use).tail;
        const int tail = suffix ? Tiles(suffix) : 0;
        const int prefix = Tiles(span) - tail;
        // State load and final store. Two subblocks on each Columns
        // owner publish readiness and acknowledge reuse of the window.
        r.end += lanes * W::State + (columns ? 2 * 2 : 0);
        // The last job loses the second AIV. Round the live row count
        // to the Cube tile width and charge its actual producer.
        const int rows = ResidualRows(span, Chunk);
        const int cost = (pair || columns) && span % (2 * Chunk)
            ? (2 * rows * unit + Chunk - 1) / Chunk - Tiles(span % (2 * Chunk)) * unit : 0;
        const Work ready = r.end + (tail ? (Work(fan) * tail + 2 * (fan - 1)) * unit + fan * cost : 0);
        r.end += prefix * unit + (tail ? 0 : cost);
        if (refine && route == FLASH_KDA_CP_DIRECT) r.end += UnpairedWork(span);
        if (pos == 0 && prev) {
            // A late incoming pair leaves the suffix producer running
            // independently. For a resident assisted pipeline, the two
            // half-width heads arrive together. Charge the slower of the
            // read stream and the two interleaved contractions, including
            // the identity times U. Keep the helper deadline below.
            if (columns && tail && live <= l2Tiles && prev->end > r.end) {
                finish = std::max(W::Products + W::D, reads);
            }
            r.end = std::max(r.end, prev->end) + lanes * W::State;
            prev->end = r.end;
            prev->pending = false;
        }
        r.end = std::max(r.end + prefix * finish, ready) + tail * finish + lanes * W::State;
        // A Columns team has two owners, each with two Vector lanes.
        // Every lane checks both producer lanes for both heads at the join.
        if (refine && columns && tail) {
            constexpr int lanesPerTeam = 2 * 2;
            r.end += lanesPerTeam * lanesPerTeam;
        }
        // The short Finish falls back from LocalStep to Step. The FP32
        // product and BF16 residual each take one GM round trip.
        if (refine && route == FLASH_KDA_CP_DIRECT && span % Chunk) {
            r.end += 2 * (2 + 1) * W::D;
        }
        r.end += (repeats - 1) * (r.end - before);
        pos += repeats * span;
    }
}

Work Direct(int Groups, const Partition &p, int heads, int route, bool localFirst, int primary, PrepPolicy policy,
            bool refine = false)
{
    const int world = static_cast<int>(p.parts.size());
    const int perOwner = route == FLASH_KDA_CP_PAIRED ? 2 : 1;
    const int stride = perOwner * primary;
    std::vector<Progress> clocks(world);
    for (int h = 0; h < heads; h += stride) {
        const Wave wave{primary, heads, h, std::min(stride, heads - h) / perOwner, policy, Groups};
        int left = 0;
        for (int i = 0; i < world; ++i) {
            clocks[i].cursor = 0;
            left += static_cast<int>(p.parts[i].size());
        }
        while (left) {
            const int before = left;
            for (int i = 0; i < world; ++i) {
                auto &r = clocks[i];
                if (r.pending || r.cursor == static_cast<int>(p.parts[i].size())) continue;
                const auto &seg = Ordered(p.parts[i], i, r.cursor, route, localFirst);
                auto *prev = i > seg.first ? &clocks[i - 1] : nullptr;
                if (prev && !prev->pending) continue;
                DirectPiece(r, prev, seg.Length(), wave, route, refine);
                // For an unbroken chain an unpaired partial second bank
                // leaves the main bank's Finish exposed before the state
                // handoff. Model one bank of lost overlap per sender.
                const int n = seg.Length();
                if (route == FLASH_KDA_CP_DIRECT && i < seg.last && p.chains.size() == 1 &&
                    n > MainTiles * Chunk && n < DirectTiles * Chunk && n % (2 * Chunk)) {
                    r.end += Work(MainTiles) * W::Direct;
                }
                r.pending = i < seg.last;
                ++r.cursor;
                --left;
            }
            if (before == left) return std::numeric_limits<Work>::max();
        }
    }
    Work end = 0;
    for (const auto &r : clocks) end = std::max(end, r.end);
    return end;
}

// Each round snapshots all issue times. Traverse destinations backwards
// so that this round's receives cannot be used by the same round's sends.
using Times = std::array<Work, MaxRanks>;
void Exchange(Times &end, Times &drain, int first, int last, int step, Work half, Work merge)
{
    for (int i = first; i + step <= last; ++i) end[i] += half;
    for (int i = last - step; i >= first; --i) {
        auto &dst = end[i + step];
        dst = std::max(dst, end[i]) + half + merge;
        drain[i] = std::max(drain[i], dst);
    }
}

// Cost the initial team conservatively. When ordering independent
// sequences on that fixed DB team, the last reader can overlap Finish.
enum class ScanOrder { Estimate, Forward, Reverse };

Work Scan(int Groups, const Partition &p, int heads, int tokens, int primary, PrepPolicy policy,
          int summaryWork = W::Summary, ScanOrder order = ScanOrder::Estimate)
{
    // Long scan chains can retain the outgoing piece even on a bridge
    // rank. Count the optional bank when comparing team sizes. Compare
    // traversal orders conservatively when a rank owns several pieces.
    constexpr int minChainRanks = 8;
    const bool whole = std::all_of(p.parts.begin(), p.parts.end(),
                                   [](const Pieces &parts) { return parts.size() == 1; });
    const bool deep = std::any_of(p.chains.begin(), p.chains.end(), [](const Chain &c) {
        return c.last - c.first + 1 >= minChainRanks;
    });
    Times end{};
    for (int h = 0; h < heads; h += primary) {
        const Wave wave{primary, heads, h, std::min(primary, heads - h), policy, Groups};
        for (size_t j = 0; j < p.chains.size(); ++j) {
            const auto &chain = p.chains[order == ScanOrder::Reverse ? p.chains.size() - 1 - j : j];
            const int first = chain.first;
            const int last = chain.last;
            Times drain{};
            auto count = [&](int r) {
                return p.parts[r][r == first ? chain.index : 0].Length();
            };
            for (int i = first; i <= last; ++i) {
                const int n = count(i);
                const bool single = p.parts[i].size() == 1;
                const int blocks = Tiles(n);
                const int summary = i < last ? blocks : 0;
                // Match KdaCpScan: only a single segment can prefetch.
                // A long segment assists the first full bank, never a replay.
                const int extent = n >= DirectTiles * Chunk ? DirectTiles * Chunk : n;
                const bool bank = n <= MainTiles * Chunk;
                PrepSplit split{};
                if (single && (bank || extent == DirectTiles * Chunk)) {
                    split = wave.Split(extent, summary ? PrepUse::Summary : PrepUse::Entry, bank);
                }
                const int tail = split.tail / Chunk;
                const int front = wave.first ? split.front / Chunk : 0;
                // A rank-local allocation failure uses bounded replay. Never
                // use the allocation result to select a collective route.
                const bool retained = deep && (whole || order == ScanOrder::Estimate) &&
                    ScanTail::ExtraTiles(n, Chunk, DirectTiles, MainTiles) != 0;
                const int evicted = !retained && summary > MainTiles ?
                    (blocks - MainTiles - 1) / SpareTiles : 0;
                // The last active owner has the fewest future heads for spill banks.
                const int future = (heads - h - wave.owners) / primary;
                // TransferBank saves replay work only for the first two main
                // windows, with an assisted first window and a later replay.
                const bool canSave = tail && n > extent && n <= 2 * MainTiles * Chunk;
                const int banks = canSave ? std::min(evicted, future * (tokens / BankRows)) : 0;
                const int unit = W::Prepare;
                const Work ready = HelperReady(wave, tail, unit) +
                                   (summary && tail ? summaryWork : 0);
                const int prefix = Tiles(extent) - tail;
                const Work work = (prefix - front) * unit + (summary ? prefix * summaryWork : 0);
                const int remaining = blocks - Tiles(extent);
                end[i] += W::State + std::max(work, ready) +
                          (Work(remaining) + (evicted - banks) * SpareTiles) * unit +
                          (summary ? (Work(remaining) + tail) * summaryWork : 0) + Work(banks) * SpareTiles * BankWork;
            }
            // Last rank consumes the exclusive entry only.
            for (int step = 1; step < last - first; step *= 2) {
                Exchange(end, drain, first, last - 1, step, W::State, W::Compose);
            }
            Exchange(end, drain, first, last, 1, W::State / 2, 0);
            for (int i = first; i <= last; ++i) {
                const Work finish = Work(Tiles(count(i))) * W::Direct;
                // RetirePrefix follows Finish, so only late credits extend
                // the owner's critical path on an established scan team.
                end[i] = (order == ScanOrder::Estimate ? std::max(end[i], drain[i]) + finish :
                          std::max(end[i] + finish, drain[i])) + W::State;
            }
        }
    }
    return *std::max_element(end.begin(), end.end());
}

// The mixed rule minimizes the largest serialized producer load for
// every window. Collapse it to a uniform template when all non-exact
// divisions require the same rounding. Inspect the global partition so
// every rank chooses the same policy, including ranks without a suffix.
PrepPolicy Rounding(int Groups, const Partition &p, int route, int main)
{
    if (main == Groups) return PrepPolicy::None;
    const int fan = (Groups - 1) / (Groups - main);
    const int width = DirectTiles * Chunk / (route == FLASH_KDA_CP_PAIRED ? 2 : 1);
    bool lower = false, upper = false;
    auto record = [&](int n) {
        if (n % (2 * Chunk) || n < 4 * Chunk) return;
        const int jobs = n / (2 * Chunk);
        if (jobs % (fan + 1) == 0) return;
        const int tail = BalancedSuffix(jobs, fan, PrepPolicy::Mixed);
        if (tail == jobs / (fan + 1)) lower = true;
        else upper = true;
    };
    for (const auto &pieces : p.parts) {
        if (route == FLASH_KDA_CP_SCAN) {
            if (pieces.size() != 1) continue;
            const int n = pieces.front().Length();
            if (n <= MainTiles * Chunk) record(n);
            else if (n >= width) record(width);
        } else {
            for (const auto &piece : pieces) {
                if (piece.Length() >= width) record(width);
                record(piece.Length() % width);
            }
        }
        if (lower && upper) return PrepPolicy::Mixed;
    }
    return upper ? PrepPolicy::Ceil : PrepPolicy::Floor;
}

bool SupportsPrimary(int route, int heads, int primary)
{
    if (route == FLASH_KDA_CP_PAIRED) return heads % 2 == 0;
    if (route == FLASH_KDA_CP_COLUMNS) return heads % 2 == 0;
    return true;
}

// Return zero when the stripe descriptor or the symmetric reservation is unavailable.
int StripeSpan(const FlashKdaCpTopology &t, const Partition &p)
{
    namespace M = MultiRootLayout;
    if (!M::EligibleWorld(t.world)) return 0;
    // Scatter and gather need enough live leaves. Short fragments
    // and plans with no long chain retain the ordinary scan protocol.
    int longest = 0;
    for (const auto &chain : p.chains) {
        const int ranks = chain.last - chain.first + 1;
        if (ranks < M::Width / 2) return 0;
        longest = std::max(longest, ranks);
    }
    if (longest <= M::Width) return 0;
    // Decide collectively. Split sequences are allowed at rank boundaries.
    for (int j = 0; j < t.world; ++j) {
        int base = j / M::Width * M::Width;
        if (p.parts[j].size() != 1 || t.rankToPe[j] != j || t.hostByPe[j] != t.hostByPe[base]) return 0;
    }
    return longest;
}

// Cost in tile-work units. The stripe protocol replaces the longest
// doubling chain, but the scatter/gather competes with the next wave.
// A3 calibration: two compose intervals up to four stripes, then credit one
// saved state transfer per stripe crossed at each further distance. Helpers and partial waves expose more of
// the handoff. No rank-local timing or allocation enters the decision.
Work StripeDelta(int Groups, int longest, int heads, int primary, int blocks, bool partial)
{
    int credit = 2 * W::Compose;
    for (int span = 4 * MultiRootLayout::Width; span < longest; span *= 2) {
        credit += (span / MultiRootLayout::Width) * W::State;
    }
    const int waves = (heads + primary - 1) / primary;
    // A short train of heads cannot hide the first remote composition.
    if (longest > 2 * MultiRootLayout::Width && waves < 3) credit -= W::Compose;
    const bool helpers = primary < Groups;
    const bool tail = heads % primary != 0 && (partial || waves > 4);
    const int pressure = 1 + helpers + tail + (helpers && waves > 4);
    return waves * (Work(pressure) * blocks - credit);
}

// A terminal private suffix competes with the incoming state when
// there is no extra relay and the sender finishes no more tiles than
// the receiver. Charge one exposed read stream, once on the critical
// rank. Longer chains already provide a full handoff interval.
Work LocalDrain(const Partition &p)
{
    int exposed = 0;
    for (int i = 1; i < static_cast<int>(p.parts.size()); ++i) {
        const auto &v = p.parts[i];
        const auto &in = v.front();
        if (v.size() == 1 || in.first != i - 1 || v.back().last != i) continue;
        if (Tiles(p.parts[i - 1].back().Length()) <= Tiles(in.Length())) {
            exposed = std::max(exposed, Tiles(v.back().end - in.end));
        }
    }
    return Work(exposed) * W::Step;
}

// A ragged Columns team has two owners with two AIVs each. Every
// lane observes its three peers and, before reusing a window, all
// four consumption receipts. The original cost counts publication;
// this bound counts the missing observations, not polling cycles.
Work ColumnChecks(const Partition &p, int heads, int primary)
{
    constexpr int lanes = 2 * 2;
    Work windows = 0;
    for (const auto &parts : p.parts) {
        Work count = 0;
        for (const auto &part : parts) count += 1 + (part.Length() - 1) / (DirectTiles * Chunk);
        windows = std::max(windows, count);
    }
    windows *= (heads + primary - 1) / primary;
    return lanes * ((lanes - 1) * windows + lanes * (windows - 1));
}

bool Select(int Groups, const Partition &p, const FlashKdaCpShape &shape, const FlashKdaCpTopology &t,
            bool singleHost, Plan &out)
{
    const int heads = shape.heads;
    const int blocks = Tiles(shape.tokens);
    const int longest = StripeSpan(t, p);
    const bool partial = p.chains.size() > 1 || !p.aligned;
    // At a terminal rank local-first can overlap a complete private piece
    // with the inbound state. Require a real reordering opportunity.
    const bool reorder = std::any_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
        return v.size() > 1 && v.front().first < v.front().last && v.back().first == v.back().last;
    });
    const Work localDrain = reorder ? LocalDrain(p) : 0;
    const bool fragmented = std::any_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
        return v.size() > 1;
    });
    const bool resident = shape.tokens <= MainTiles * Chunk && p.aligned && !fragmented &&
        std::any_of(p.chains.begin(), p.chains.end(), [](const Chain &c) { return c.last - c.first >= 7; });
    Work best = std::numeric_limits<Work>::max();
    bool multi = false;
    struct Recurrence {
        Work cost;
        int route;
        int primary;
        bool local;
        PrepPolicy split;
    };
    Recurrence alternative{best, 0, 0, false, PrepPolicy::None};
    Recurrence recurrence = alternative;
    Work unassistedCost = best;
    bool unassistedLocal = false;
    auto offer = [&](int route) {
        const bool scan = route == FLASH_KDA_CP_SCAN;
        const bool ragged = !p.aligned && (route == FLASH_KDA_CP_PAIRED || route == FLASH_KDA_CP_COLUMNS);
        // Two adjacent V halves must stay together. The arena has eight
        // helper banks, each capable of serving at most five primary slots.
        for (int main = Groups - 8; main <= Groups; main += 2) {
            const int aux = Groups - main;
            if (aux && main > 5 * aux) continue;
            if (!SupportsPrimary(route, heads, main)) continue;
            const int waves = (heads + main - 1) / main;
            for (auto policy : {PrepPolicy::Mixed, PrepPolicy::Pipeline, PrepPolicy::Shared, PrepPolicy::Lookahead}) {
                if (main == Groups && policy != PrepPolicy::Mixed) continue;
                if (policy == PrepPolicy::Shared && (ragged || main != 2 * aux || route != FLASH_KDA_CP_COLUMNS)) continue;
                if (policy == PrepPolicy::Lookahead &&
                    (!scan || main != 2 * aux || heads % main || shape.tokens > MainTiles * Chunk)) continue;
                bool local = false;
                Work cost;
                if (scan) {
                    // Evaluate the serialized relay before choosing the split.
                    // Remove its common traffic to keep the same units as C1.
                    cost = Scan(Groups, p, heads, shape.tokens, main, policy, resident ? W::ScanRelay : W::Summary);
                    if (resident) {
                        cost -= waves * blocks * (W::ScanRelay - W::Summary);
                        if (main < Groups) {
                            // Beyond a stripe the helper join also competes
                            // with the inter-stripe summary relay.
                            const int relay = t.world > MultiRootLayout::Width ? blocks + 2 * W::State : 0;
                            cost += waves * (4 * W::Compose + 4 * W::State + relay);
                        }
                    }
                } else {
                    cost = Direct(Groups, p, heads, route, local, main, policy);
                    if (reorder) {
                        Work early = Direct(Groups, p, heads, route, true, main, policy);
                        if (route == FLASH_KDA_CP_DIRECT && early != std::numeric_limits<Work>::max()) {
                            early += localDrain;
                        }
                        local = early < cost;
                        cost = std::min(cost, early);
                    }
                    if (cost == std::numeric_limits<Work>::max()) continue;
                    if (route == FLASH_KDA_CP_PAIRED) {
                        // Full teams avoid the helper join on a fragmented pair.
                        if (local || (fragmented && main == Groups)) cost -= Work(blocks) * W::Update;
                        // Credit state writes only after two complete windows.
                        const int overlap = std::max(0, blocks - DirectTiles / 2);
                        if ((p.chains.size() == 1 || local) && overlap >= DirectTiles / 2) {
                            const int reuse = std::max(0, heads / (2 * main) - 1);
                            cost -= Work(reuse) * overlap * W::Update;
                        }
                    }
                }
                if (route == FLASH_KDA_CP_COLUMNS && !aux) {
                    unassistedCost = cost;
                    unassistedLocal = local;
                }
                auto consider = [&](Work time, bool tree) {
                    if (time >= best) return;
                    best = time;
                    multi = tree;
                    out.route = route;
                    out.ragged = ragged;
                    out.primary = main;
                    out.localFirst = local;
                    out.split = policy;
                };
                if (!scan && route != FLASH_KDA_CP_DIRECT && cost < alternative.cost) {
                    alternative = {cost, route, main, local, policy};
                }
                consider(cost, false);
                if (scan && longest && main % MultiRootLayout::Width == 0) {
                    consider(cost + StripeDelta(Groups, longest, heads, main, blocks, partial), true);
                }
            }
        }
    };
    if (singleHost) {
        offer(FLASH_KDA_CP_DIRECT);
        offer(FLASH_KDA_CP_PAIRED);
        offer(FLASH_KDA_CP_COLUMNS);
        recurrence = {best, out.route, out.primary, bool(out.localFirst), out.split};
    }
    offer(FLASH_KDA_CP_SCAN);
    // C1 streams successive head waves along the chain. Multi-root C3
    // must retire the stripe's readers before reusing its slots. Estimate
    // this inter-wave dependency separately from the within-wave scan.
    if (multi && recurrence.route) {
        int levels = 0;
        for (int step = 1; step < longest - 1; step *= 2) ++levels;
        const int transitions = (heads - 1) / out.primary;
        const Work exposed = std::max<Work>(0, Work(levels) * W::Compose - Work(blocks) * W::Update);
        if (recurrence.cost < best + transitions * exposed) {
            multi = false;
            out.route = recurrence.route;
            out.primary = recurrence.primary;
            out.localFirst = recurrence.local;
            out.split = recurrence.split;
            out.ragged = !p.aligned && out.route != FLASH_KDA_CP_DIRECT;
        }
    }
    // Correct the intra-C1 comparison without changing the choice
    // between a recurrence and a scan. Reuse the best non-Direct plan.
    if (out.route == FLASH_KDA_CP_DIRECT && !p.aligned && alternative.route) {
        Work revised = Direct(Groups, p, heads, out.route, out.localFirst, out.primary, out.split, true);
        if (out.localFirst) revised += localDrain;
        if (alternative.route == FLASH_KDA_CP_COLUMNS) {
            alternative.cost += ColumnChecks(p, heads, alternative.primary);
        }
        if (alternative.cost < revised) {
            out.route = alternative.route;
            out.primary = alternative.primary;
            out.localFirst = alternative.local;
            out.split = alternative.split;
            out.ragged = true;
        }
    }
    // Balanced suffixes minimize producer load without pricing the join.
    // Recheck the choice if they cost another wave. Pipeline already
    // budgets the fill and overlaps the suffix with prefix consumption.
    if (out.route == FLASH_KDA_CP_COLUMNS && out.split == PrepPolicy::Mixed &&
        (heads - 1) / out.primary > (heads - 1) / Groups) {
        const Work revised = Direct(Groups, p, heads, out.route, out.localFirst, out.primary,
                                    out.split, true);
        if (unassistedCost < revised) {
            out.primary = Groups;
            out.localFirst = unassistedLocal;
        }
    }
    if (out.primary == Groups) out.split = PrepPolicy::None;
    else if (!out.ragged && out.split == PrepPolicy::Mixed) {
        // Rounding assumes constant fanout and uniform full windows.
        const bool variable = out.route == FLASH_KDA_CP_PAIRED &&
            (heads % (2 * out.primary) || shape.tokens > DirectTiles * Chunk / 2);
        const bool partialColumns = out.route == FLASH_KDA_CP_COLUMNS && out.primary != 2 * (Groups - out.primary) && heads % out.primary;
        if (!variable && !partialColumns) out.split = Rounding(Groups, p, out.route, out.primary);
    }
    return multi;
}

void PlanMultiRoot(const FlashKdaCpTopology &t, const Partition &p, Plan &out)
{
    namespace M = MultiRootLayout;
    static_assert(8 + M::Words <= HeaderWords && MaxRanks <= M::Width * (1 << M::Levels));
    auto *m = out.meta + 8;
    const int base = t.rank / M::Width * M::Width;
    m[M::Rank] = t.rank;
    m[M::Stripes] = t.world / M::Width;
    for (int j = 0; j < M::Width; ++j) {
        const auto &piece = p.parts[base + j][0];
        m[M::First + j] = piece.first - base;
        if (piece.last > base + j) m[M::Active] |= 1 << j;
    }
    m[M::Previous] = base ? p.parts[base - 1][0].first : 0;
    for (int d = 0; d < M::Levels; ++d) {
        const int target = base + (M::Width << d);
        m[M::Forward + d] = base && target < t.world && p.parts[target][0].first < base;
    }
}
} // namespace

int Plan::CacheTokens(int groups) const
{
    const int length = OutgoingTokens();
    // Only a plain full team has two free rolling slots. The existing
    // allocator still owns the limit, fallback and lifetime of both tiers.
    if (primary == groups && !UsesMultiRoot()) {
        return std::min(length, ScanTail::MaxBanks * MainTiles * Chunk);
    }
    return length;
}

bool ValidTopology(const FlashKdaCpTopology &t, bool &singleHost)
{
    if (t.world < 2 || t.world > MaxRanks || t.rank < 0 || t.rank >= t.world ||
        !t.rankToPe || !t.hostByPe) return false;
    bool seen[MaxRanks]{};
    singleHost = true;
    for (int i = 0; i < t.world; ++i) {
        int pe = t.rankToPe[i];
        if (pe < 0 || pe >= t.world || seen[pe] || t.hostByPe[pe] < 0) return false;
        seen[pe] = true;
        singleHost &= t.hostByPe[pe] == t.hostByPe[0];
    }
    return true;
}

bool BuildPlan(const FlashKdaCpTopology &t, const FlashKdaCpShape &shape, Plan &out, int Groups)
{
    bool singleHost;
    Partition p;
    if (Groups != 24 && Groups != 20) return false;
    if (!ValidTopology(t, singleHost) || !PartitionSequences(t.world, shape, p)) return false;
    out = {};
    const bool multi = Select(Groups, p, shape, t, singleHost, out);
    // Keep route, stripe eligibility and packet owners unchanged. Reversing
    // the chain traversal advances the outgoing suffix past an unrelated
    // incoming prefix. Each individual chain still runs in rank order.
    bool reverse = false;
    if (out.route == FLASH_KDA_CP_SCAN && !multi &&
        std::any_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
            return v.size() > 1 && v.front().first < v.front().last;
        })) {
        // Use the complete partition on every rank. Retain the original
        // order when the forecasts differ by at most one state transfer.
        const auto cost = [&](ScanOrder order) {
            return Scan(Groups, p, shape.heads, shape.tokens, out.primary, out.split, W::Summary, order);
        };
        reverse = cost(ScanOrder::Reverse) + W::State < cost(ScanOrder::Forward);
    }
    const int rank = t.rank;
    const auto &parts = p.parts[rank];
    auto *meta = out.meta;
    meta[0] = shape.tokens;
    meta[1] = shape.heads;
    meta[2] = static_cast<int>(parts.size());
    out.meta[QkGroupWord] = 1;
    out.meta[ModeWord] = LegacyMode;
    float scale = 0.08838834764831845F, bound = -5.0F;
    std::memcpy(meta + ScaleWord, &scale, sizeof(float));
    std::memcpy(meta + BoundWord, &bound, sizeof(float));
    out.words = HeaderWords;
    for (int i = 0; i < meta[2]; ++i) {
        const int index = reverse ? meta[2] - 1 - i : i;
        const auto &s = Ordered(parts, rank, index, out.route, out.localFirst);
        out.longest = std::max(out.longest, s.Length());
        auto *desc = meta + 3 + 5 * i;
        desc[0] = s.begin;
        desc[1] = s.end;
        desc[2] = rank > s.first ? t.rankToPe[rank - 1] : -1;
        desc[3] = rank < s.last ? t.rankToPe[rank + 1] : -1;
        // Contiguous partitions use the front half only.
        if (out.route == FLASH_KDA_CP_SCAN) {
            for (int dir : {-1, 1}) {
                for (int level = 0; level < Levels; ++level) {
                    const int j = rank + dir * (1 << level);
                    const bool active = rank < s.last && j >= s.first && j < s.last;
                    meta[out.words++] = active ? t.rankToPe[j] : -1;
                }
            }
        } else {
            meta[out.words++] = 0; // direct recurrence, no summary prefix
        }
    }
    if (multi) PlanMultiRoot(t, p, out);
    return true;
}
} // namespace FlashKdaCp::Host
