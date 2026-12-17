// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "plan.h"
#include "../op_kernel/prepare_split.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace FlashKdaCp::Host {
namespace {
constexpr int Chunk = 64;
constexpr int Workers = 16;
constexpr int Helpers = 8;
constexpr int MainTiles = 128;
constexpr int SpareTiles = 32;
constexpr int DirectTiles = MainTiles + SpareTiles;
constexpr int StreamTiles = 64;
constexpr int StreamDepth = 4;
constexpr int StreamHeads = 8;
constexpr int BankRows = 7232;

// A3 E4a effective us, measured in the shared-head wave (not single-core
// peak rates). Medians of the held-out HV folds. Common setup cancels.
// See docs/design.md for the shared rates and limits of this fit.
struct A3 {
    static constexpr double segment = 15.496947004638175;
    static constexpr double prepare = 4.886830265591879;
    static constexpr double finish = 3.0829691906208536;
    static constexpr double handoff = 5.137708626195078;
    static constexpr double pairPrepare = 10.610685483643572;
    static constexpr double pairFinish = 3.3771491964843805;
    static constexpr double columnPrepare = 4.731867375933709;
    static constexpr double columnFinish = 2.3452136455760804;
    static constexpr double summary = 4.329141687406488;
    static constexpr double compose = 30.3741180697668;
    static constexpr double bank = 73.70136018189883;
    // Median ratio of observed to modeled Stream/Direct runtimes at the
    // reference split. This accounts for queue and producer handoffs.
    static constexpr double streamScale = 1.04807606;
    // Uncovered part of a state shift. Summary sends two matrices.
    static constexpr double shift = 3.7342356565134294e-6;
};

int Tiles(int length) { return (length + Chunk - 1) / Chunk; }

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
    bool paired = true;
    bool columns = true;
};

bool PartitionSequences(int world, const FlashKdaCpShape &shape, Partition &p)
{
    const int n = shape.tokens;
    const auto *edges = shape.cuSeqlens;
    const int count = shape.boundaryCount;
    if (!edges || n < 1 || n > 16384 || count < 2 || count > world * MaxSegments + 1 ||
        (shape.heads < 24 || shape.heads > 128 || shape.heads % 8 != 0) ||
        edges[0] != 0 || edges[count - 1] != world * n) {
        return false;
    }
    p.parts.resize(world);
    for (int i = 1; i < count; ++i) {
        if (edges[i] <= edges[i - 1] || edges[i] > world * n) return false;
        const int lo = static_cast<int>(edges[i - 1]);
        const int hi = static_cast<int>(edges[i]);
        const int first = lo / n;
        const int last = (hi - 1) / n;
        p.chains.push_back({first, last, static_cast<int>(p.parts[first].size())});
        for (int r = first; r <= last; ++r) {
            if (p.parts[r].size() >= MaxSegments) return false;
            const int begin = std::max(0, lo - r * n);
            const int end = std::min(n, hi - r * n);
            p.parts[r].push_back({begin, end, first, last});
            p.columns &= (end - begin) % (2 * Chunk) == 0;
            p.paired &= 2 * Tiles(end - begin) <= DirectTiles;
        }
    }
    p.paired &= p.columns;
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
    double end = 0;
    double producer[2]{};
    double released[StreamDepth]{};
    int seq = 0;
    int cursor = 0;
    bool pending = false;
};

void DirectPiece(Progress &r, Progress *prev, int length, int heads, int route)
{
    const bool stream = route == FLASH_KDA_CP_STREAM;
    const bool pair = route == FLASH_KDA_CP_PAIRED;
    const bool columns = route == FLASH_KDA_CP_COLUMNS;
    const int width = (stream ? StreamTiles : DirectTiles) * Chunk;
    const double lanes = route == FLASH_KDA_CP_DIRECT ? 1.0 : 2.0;
    for (int pos = 0; pos < length; pos += width) {
        const int span = std::min(width, length - pos);
        const int blocks = Tiles(span);
        double ready = r.end;
        const int slot = r.seq % StreamDepth;
        if (stream) {
            auto &producer = r.producer[slot % 2];
            producer = std::max(producer, r.released[slot]) + lanes * A3::segment + blocks * A3::prepare;
            if (pos == 0 && r.cursor != 0) r.end += lanes * A3::segment;
            ready = producer;
        } else {
            double prepare = blocks * (columns ? A3::columnPrepare : pair ? A3::pairPrepare : A3::prepare);
            if (pair) {
                // The paired fit prices both heads at the quarter-tail reference.
                // Correct the one head exposed at the shared helper join.
                const int ref = (blocks / 8) * 2;
                const int tail = SplitPrepare(span, heads, Workers, Helpers, PrepUse::Pair,
                                              false, Chunk, SpareTiles).tail / Chunk;
                prepare -= (tail - ref) * prepare / (2 * (blocks - ref));
            }
            r.end += lanes * A3::segment + prepare;
        }
        if (pos == 0 && prev) {
            // A blocking send leases the sender through receiver acquisition.
            r.end = std::max(r.end, prev->end) + lanes * A3::handoff;
            prev->end = r.end;
            prev->pending = false;
        }
        if (stream) {
            r.end = std::max(ready, r.end) + blocks * A3::pairFinish;
            r.released[slot] = r.end;
            ++r.seq;
        } else {
            r.end += blocks * (columns ? A3::columnFinish : pair ? A3::pairFinish : A3::finish);
        }
    }
}

double Direct(const Partition &p, int heads, int route, bool localFirst)
{
    const int world = static_cast<int>(p.parts.size());
    const int stride = route == FLASH_KDA_CP_STREAM ? StreamHeads :
                       route == FLASH_KDA_CP_PAIRED ? 2 * Workers : Workers;
    std::vector<Progress> clocks(world);
    for (int h = 0; h < heads; h += stride) {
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
                DirectPiece(r, prev, seg.Length(), heads, route);
                r.pending = i < seg.last;
                ++r.cursor;
                --left;
            }
            if (before == left) return std::numeric_limits<double>::infinity();
        }
    }
    double end = 0;
    for (const auto &r : clocks) end = std::max(end, r.end);
    return end;
}


// Each round snapshots all issue times. Traverse destinations backwards
// so that this round's receives cannot be used by the same round's sends.
using Times = std::array<double, MaxRanks>;
void Exchange(Times &end, Times &drain, int first, int last, int step, double half, double merge)
{
    for (int i = first; i + step <= last; ++i) end[i] += half;
    for (int i = last - step; i >= first; --i) {
        auto &dst = end[i + step];
        dst = std::max(dst, end[i]) + half + merge;
        drain[i] = std::max(drain[i], dst);
    }
}

double Scan(const Partition &p, int heads, int tokens)
{
    Times end{};
    for (int h = 0; h < heads; h += Workers) {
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
                // The scan rates were measured with one helper per four
                // heads. Charge the exposed main-lane work in those units.
                const int unit = 2 * Chunk;
                int tail = single && blocks <= MainTiles && n % unit == 0 ? n / (4 * unit) * unit : 0;
                const int front = tail && h ? n * 3 / (Workers * unit) * unit : 0;
                if (single && n >= DirectTiles * Chunk) tail = 48 * Chunk;
                int banks = 0;
                int evicted = 0;
                if (summary > MainTiles) {
                    evicted = (blocks - MainTiles - 1) / SpareTiles;
                    const int future = (heads - h) / Workers - 1;
                    if (tail) banks = std::min(evicted, future * (tokens / BankRows));
                }
                const int prep = blocks + (evicted - banks) * SpareTiles - (tail + front) / Chunk;
                end[i] += A3::segment / 2 + prep * (A3::prepare * 4 / 3) +
                          summary * A3::summary + banks * A3::bank;
            }
            // Last rank consumes the exclusive entry only.
            for (int step = 1; step < last - first; step *= 2) {
                Exchange(end, drain, first, last - 1, step, A3::shift, A3::compose);
            }
            Exchange(end, drain, first, last, 1, A3::shift / 2, 0);
            for (int i = first; i <= last; ++i) {
                end[i] = std::max(end[i], drain[i]) + Tiles(count(i)) * A3::finish;
            }
        }
    }
    return *std::max_element(end.begin(), end.end());
}

// Fitted to relative time residuals for the two resident C1 kernels.
// Normalize work in 128-tile cache banks. The dispatch estimator only
// sees global dimensions; segment boundaries still determine eligibility.
double UnassistedCost(int heads, int tokens, int route, double depth)
{
    const bool pair = route == FLASH_KDA_CP_PAIRED;
    const PrepUse use = pair ? PrepUse::Pair : PrepUse::Columns;
    const int tail = SplitPrepare(tokens, heads, Workers, Helpers, use, false, Chunk, SpareTiles).tail;
    // One of two paired heads is exposed at the join. Both Columns
    // consumers wait for both producers, exposing the entire suffix.
    const double exposed = static_cast<double>(tail) / (pair ? 2 : 1);
    constexpr double suffixCost = 0.110802511819;
    constexpr double depthCost = 0.038402159939;
    return (suffixCost * exposed + depthCost * depth * tokens) / (MainTiles * Chunk);
}

bool SupportsPrimary(int route, int heads, int primary)
{
    if (route == FLASH_KDA_CP_PAIRED) return primary == 24 || heads % (2 * primary) == 0;
    if (route == FLASH_KDA_CP_COLUMNS) return primary == 24 || (primary == Workers && heads % Workers == 0);
    if (route == FLASH_KDA_CP_STREAM) return primary == Workers;
    return true;
}

// All scores use the calibrated 16+8 clock for their own route. Score
// only assignments the kernel can actually execute, including tail waves.
double RelativeTime(int cp, int heads, int tokens, int route, int workers)
{
    if (!SupportsPrimary(route, heads, workers)) return std::numeric_limits<double>::infinity();
    if (workers == Workers) return 1;
    const bool pair = route == FLASH_KDA_CP_PAIRED;
    auto waves = [=](int m) { return 1 + (heads - 1) / ((pair ? 2 : 1) * m); };
    const double change = static_cast<double>(waves(workers)) / waves(Workers) - 1;
    const double depth = std::log2(static_cast<double>(cp));
    const double inverse = static_cast<double>(Chunk) / tokens;
    if (workers == 20) {
        return 1 + 0.150231260399 + 0.813722223370 * change - 0.006975316017 * depth
               + 0.083725709136 * inverse;
    }
    double time = 1 + 0.287935410862 + 0.906756196747 * change - 0.002978632104 * depth
                  - 2.54372585515 * inverse;
    if (pair || route == FLASH_KDA_CP_COLUMNS) time += UnassistedCost(heads, tokens, route, depth);
    // Do not extrapolate a nonphysical speedup for sub-tile sequences.
    return time > 0 ? time : std::numeric_limits<double>::infinity();
}

// The final summarizer receives the inclusive prefix, then sends B to
// the terminal rank. Count remote incoming rounds on this dependency
// chain, not all links or the size of the communicator. Independent
// sequences can overlap. Use the longest exposed chain as a proxy.
double PipelineDelta(const Partition &p, const FlashKdaCpTopology &t)
{
    // A3 G0 median regression of (pipeline - doubling) us per wave.
    constexpr double extraWork = 1.16;
    constexpr double remoteAck = 8.37025;
    double hidden = 0;
    auto host = [&](int rank) { return t.hostByPe[t.rankToPe[rank]]; };
    for (const auto &chain : p.chains) {
        const int sender = chain.last - 1;
        if (sender <= chain.first) continue;
        int remote = 0;
        for (int distance = 1; distance <= sender - chain.first; distance *= 2) {
            if (host(sender - distance) != host(sender)) ++remote;
        }
        // Cannot hide more acknowledgement time than the available Finish.
        const int blocks = Tiles(p.parts[sender].front().Length());
        hidden = std::max(hidden, std::min(blocks * A3::finish, remote * remoteAck));
    }
    return extraWork - hidden;
}

void Select(const Partition &p, const FlashKdaCpShape &shape, const FlashKdaCpTopology &t,
            bool singleHost, Plan &out)
{
    const int cp = static_cast<int>(p.parts.size());
    const int heads = shape.heads;
    const int tokens = shape.tokens;
    double best = std::numeric_limits<double>::infinity();
    auto offer = [&](int route, int primary, bool local, bool pipeline, double time) {
        if (time >= best) return;
        best = time;
        out.route = route;
        out.primary = primary;
        out.localFirst = local;
        out.pipeline = pipeline;
    };
    auto direct = [&](int route, bool local) {
        const double scale = route == FLASH_KDA_CP_STREAM ? A3::streamScale : 1;
        const double time = scale * Direct(p, heads, route, local);
        for (int main : {16, 20, 24}) {
            if (!SupportsPrimary(route, heads, main)) continue;
            offer(route, main, local, false, time * RelativeTime(cp, heads, tokens, route, main));
        }
    };
    if (singleHost) {
        direct(FLASH_KDA_CP_DIRECT, false);
        direct(FLASH_KDA_CP_DIRECT, true);
        if (p.paired) {
            direct(FLASH_KDA_CP_PAIRED, false);
            direct(FLASH_KDA_CP_PAIRED, true);
        }
        direct(FLASH_KDA_CP_STREAM, false);
        if (p.columns) direct(FLASH_KDA_CP_COLUMNS, false);
    }
    const double reference = Scan(p, heads, tokens);
    const double perWave = PipelineDelta(p, t);
    for (int main : {16, 20, 24}) {
        const double time = reference * RelativeTime(cp, heads, tokens, FLASH_KDA_CP_SCAN, main);
        offer(FLASH_KDA_CP_SCAN, main, false, false, time);
        const int waves = 1 + (heads - 1) / main;
        offer(FLASH_KDA_CP_SCAN, main, false, true, time + waves * perWave);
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
    Select(p, shape, t, singleHost, out);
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
    return true;
}
} // namespace FlashKdaCp::Host