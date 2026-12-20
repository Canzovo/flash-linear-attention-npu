// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "plan.h"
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
constexpr int Groups = 24;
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

    int Helpers() const { return Groups - primary; }
    int Fan() const { return Helpers() ? std::min(owners, primary / Helpers()) : 0; }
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

void DirectPiece(Progress &r, Progress *prev, int length, const Wave &wave, int route)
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
        const int span = std::min(width, length - pos);
        const int repeats = pos && span == width ? (length - pos) / width : 1;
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
        const int tail = wave.Split(span, use).tail / Chunk;
        const int prefix = Tiles(span) - tail;
        // State load and final store. Two subblocks on each Columns
        // owner publish readiness and acknowledge reuse of the window.
        r.end += lanes * W::State + (columns ? 2 * 2 : 0);
        const Work ready = r.end + HelperReady(wave, tail, unit);
        r.end += prefix * unit;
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
        r.end += (repeats - 1) * (r.end - before);
        pos += repeats * span;
    }
}

Work Direct(const Partition &p, int heads, int route, bool localFirst, int primary, PrepPolicy policy)
{
    const int world = static_cast<int>(p.parts.size());
    const int perOwner = route == FLASH_KDA_CP_PAIRED ? 2 : 1;
    const int stride = perOwner * primary;
    std::vector<Progress> clocks(world);
    for (int h = 0; h < heads; h += stride) {
        const Wave wave{primary, heads, h, std::min(stride, heads - h) / perOwner, policy};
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
                DirectPiece(r, prev, seg.Length(), wave, route);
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

Work Scan(const Partition &p, int heads, int tokens, int primary, PrepPolicy policy,
          int summaryWork = W::Summary)
{
    // All ranks share the same launch. Credit the optional tail bank only
    // on long chains of whole-rank pieces. Short chains and fragmented
    // partitions keep the conservative replay cost (see design notes).
    constexpr int minChainRanks = 8;
    const bool whole = std::all_of(p.parts.begin(), p.parts.end(),
                                   [](const Pieces &parts) { return parts.size() == 1; });
    const bool deep = whole && std::any_of(p.chains.begin(), p.chains.end(), [](const Chain &c) {
        return c.last - c.first + 1 >= minChainRanks;
    });
    Times end{};
    for (int h = 0; h < heads; h += primary) {
        const Wave wave{primary, heads, h, std::min(primary, heads - h), policy};
        for (const auto &chain : p.chains) {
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
                const bool retained = deep &&
                    ScanTail::ExtraTiles(n, Chunk, DirectTiles, MainTiles) != 0;
                const int evicted = !retained && summary > MainTiles ?
                    (blocks - MainTiles - 1) / SpareTiles : 0;
                // The last active owner has the fewest future heads for spill banks.
                const int future = (heads - h - wave.owners) / primary;
                const int banks = tail ? std::min(evicted, future * (tokens / BankRows)) : 0;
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
                end[i] = std::max(end[i], drain[i]) + Work(Tiles(count(i))) * W::Direct + W::State;
            }
        }
    }
    return *std::max_element(end.begin(), end.end());
}

// The mixed rule minimizes the largest serialized producer load for
// every window. Collapse it to a uniform template when all non-exact
// divisions require the same rounding. Inspect the global partition so
// every rank chooses the same policy, including ranks without a suffix.
PrepPolicy Rounding(const Partition &p, int route, int main)
{
    if (main == Groups) return PrepPolicy::None;
    const int fan = main / (Groups - main);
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
    if (route == FLASH_KDA_CP_PAIRED) return primary == 24 || heads % (2 * primary) == 0;
    if (route == FLASH_KDA_CP_COLUMNS) return primary == 24 || (primary == 16 && heads % primary == 0);
    return true;
}

void Select(const Partition &p, const FlashKdaCpShape &shape, bool singleHost, Plan &out)
{
    Work best = std::numeric_limits<Work>::max();
    auto offer = [&](int route, bool local) {
        for (int main : {16, 20, 24}) {
            if (!SupportsPrimary(route, shape.heads, main)) continue;
            for (auto policy : {PrepPolicy::Mixed, PrepPolicy::Pipeline, PrepPolicy::Shared}) {
                if (policy == PrepPolicy::Shared && (main != 16 || route != FLASH_KDA_CP_COLUMNS)) continue;
                if (main == Groups && policy == PrepPolicy::Pipeline) continue;
                const Work time = route == FLASH_KDA_CP_SCAN ?
                    Scan(p, shape.heads, shape.tokens, main, policy) :
                    Direct(p, shape.heads, route, local, main, policy);
                if (time >= best) continue;
                best = time;
                out.route = route;
                out.primary = main;
                out.localFirst = local;
                out.split = policy;
            }
        }
    };
    if (singleHost) {
        offer(FLASH_KDA_CP_DIRECT, false);
        offer(FLASH_KDA_CP_DIRECT, true);
        if (p.aligned) {
            offer(FLASH_KDA_CP_PAIRED, false);
            offer(FLASH_KDA_CP_PAIRED, true);
            offer(FLASH_KDA_CP_COLUMNS, false);
            offer(FLASH_KDA_CP_COLUMNS, true);
        }
    }
    offer(FLASH_KDA_CP_SCAN, false);
    // The overlap of the GM relay with A/B update is uncertain. Compare
    // layouts at the state-traffic bound, then resolve the prefetch
    // distance at the serialized relay bound for this selected layout.
    if (out.route == FLASH_KDA_CP_SCAN && out.primary == 16 && shape.heads % out.primary == 0 &&
        shape.heads > out.primary && shape.tokens <= MainTiles * Chunk) {
        const auto staged = [&](PrepPolicy policy) {
            return Scan(p, shape.heads, shape.tokens, out.primary, policy, W::ScanRelay);
        };
        if (staged(PrepPolicy::Lookahead) < staged(out.split)) out.split = PrepPolicy::Lookahead;
    }
    if (out.split == PrepPolicy::Mixed) out.split = Rounding(p, out.route, out.primary);
}

// A single collective decision based only on the global partition and schedule.
// For a short window scatter cost is amortized by shorter inter-host chains.
// Longer windows favor the head overlap of doubling, especially with helpers.
bool PreferMultiRoot(int world, int heads, int tokens, int primary, bool singleChain)
{
    namespace M = MultiRootLayout;
    if (world > 8 * M::Width) return tokens <= MainTiles * Chunk;
    const int waves = (heads + primary - 1) / primary;
    const bool fullTeam = primary == Groups;
    // Four stripes need two inter-stripe rounds. Only unbroken, wide scans
    // amortize them consistently. Do not override the primary planner.
    if (world == 4 * M::Width && (!singleChain || !fullTeam || heads < 64)) return false;
    if (Tiles(tokens) <= MainTiles / 4) return true;
    if (!fullTeam || waves < 3 || waves > 4 || Tiles(tokens) > MainTiles / 2) return false;
    // A reset plus a partial head wave leaves too few useful scatter edges.
    return singleChain || heads % primary == 0;
}

void PlanMultiRoot(const FlashKdaCpTopology &t, const Partition &p, Plan &out)
{
    namespace M = MultiRootLayout;
    static_assert(8 + M::Words <= HeaderWords && MaxRanks <= M::Width * (1 << M::Levels));
    if (out.route != FLASH_KDA_CP_SCAN || out.primary % M::Width || !M::EligibleWorld(t.world) ||
        !PreferMultiRoot(t.world, out.meta[1], out.meta[0], out.primary, p.chains.size() == 1)) return;
    // Scatter and gather need enough live leaves. Short fragments
    // and plans with no long chain retain the ordinary scan protocol.
    int longest = 0;
    for (const auto &chain : p.chains) {
        const int ranks = chain.last - chain.first + 1;
        if (ranks < M::Width / 2) return;
        longest = std::max(longest, ranks);
    }
    if (longest <= M::Width) return;
    // Decide collectively. Split sequences are allowed at rank boundaries.
    for (int j = 0; j < t.world; ++j) {
        int base = j / M::Width * M::Width;
        if (p.parts[j].size() != 1 || t.rankToPe[j] != j || t.hostByPe[j] != t.hostByPe[base]) return;
    }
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

bool BuildPlan(const FlashKdaCpTopology &t, const FlashKdaCpShape &shape, Plan &out)
{
    bool singleHost;
    Partition p;
    if (!ValidTopology(t, singleHost) || !PartitionSequences(t.world, shape, p)) return false;
    out = {};
    Select(p, shape, singleHost, out);
    const int rank = t.rank;
    const auto &parts = p.parts[rank];
    auto *meta = out.meta;
    meta[0] = shape.tokens;
    meta[1] = shape.heads;
    meta[2] = static_cast<int>(parts.size());
    out.words = HeaderWords;
    for (int i = 0; i < meta[2]; ++i) {
        const auto &s = Ordered(parts, rank, i, out.route, out.localFirst);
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
    PlanMultiRoot(t, p, out);
    return true;
}
} // namespace FlashKdaCp::Host