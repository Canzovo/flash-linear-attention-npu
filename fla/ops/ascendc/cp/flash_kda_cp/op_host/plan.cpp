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
constexpr int Groups = 24;
constexpr int MainTiles = 128;
constexpr int SpareTiles = 32;
constexpr int DirectTiles = MainTiles + SpareTiles;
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
    bool aligned = true;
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
    double end = 0;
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

    int Helpers() const { return Groups - primary; }
    int Fan() const { return Helpers() ? std::min(owners, primary / Helpers()) : 0; }
    PrepSplit Split(int length, PrepUse use, bool bank = false) const
    {
        return SplitPrepare(length, heads, primary, Helpers(), use, bank, Chunk, SpareTiles);
    }
};

// The shared preparation rates were measured with one quarter of the
// blocks offloaded. Convert to a cost per block of actual producer work.
double PrepareUnit(double rate) { return rate * 4 / 3; }

// Time until the last owner of a fan can finish the piece. The helper
// prepares the suffix serially while the owners prepare and consume the
// prefix. Startup of the first job is shared with the main path.
double HelperReady(const Wave &wave, int tail, double unit, double startup)
{
    if (!tail) return 0;
    return wave.Fan() * tail * unit + (wave.Fan() - 1) * startup;
}

void DirectPiece(Progress &r, Progress *prev, int length, const Wave &wave, int route)
{
    const bool pair = route == FLASH_KDA_CP_PAIRED;
    const bool columns = route == FLASH_KDA_CP_COLUMNS;
    const int width = DirectTiles * Chunk / (pair ? 2 : 1);
    const double lanes = route == FLASH_KDA_CP_DIRECT ? 1.0 : 2.0;
    const double unit = PrepareUnit(columns ? A3::columnPrepare : pair ? A3::pairPrepare : A3::prepare);
    const double finish = columns ? A3::columnFinish : pair ? A3::pairFinish : A3::finish;
    const auto use = pair ? PrepUse::Pair : columns ? PrepUse::Columns : PrepUse::Direct;
    for (int pos = 0; pos < length; pos += width) {
        const int span = std::min(width, length - pos);
        const int tail = wave.Split(span, use).tail / Chunk;
        const int prefix = Tiles(span) - tail;
        // Pair costs already cover both heads. Columns prepares one head
        // per producer, but both column owners must reach the join.
        r.end += lanes * A3::segment;
        const double ready = r.end + HelperReady(wave, tail, unit, pair ? 2 * A3::segment : A3::segment);
        r.end += prefix * unit;
        if (pos == 0 && prev) {
            r.end = std::max(r.end, prev->end) + lanes * A3::handoff;
            prev->end = r.end;
            prev->pending = false;
        }
        r.end = std::max(r.end + prefix * finish, ready) + tail * finish;
    }
}

double Direct(const Partition &p, int heads, int route, bool localFirst, int primary)
{
    const int world = static_cast<int>(p.parts.size());
    const int perOwner = route == FLASH_KDA_CP_PAIRED ? 2 : 1;
    const int stride = perOwner * primary;
    std::vector<Progress> clocks(world);
    for (int h = 0; h < heads; h += stride) {
        const Wave wave{primary, heads, h, std::min(stride, heads - h) / perOwner};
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

double Scan(const Partition &p, int heads, int tokens, int primary)
{
    Times end{};
    for (int h = 0; h < heads; h += primary) {
        const Wave wave{primary, heads, h, std::min(primary, heads - h)};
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
                const int evicted = summary > MainTiles ? (blocks - MainTiles - 1) / SpareTiles : 0;
                // The last active owner has the fewest future heads for spill banks.
                const int future = (heads - h - wave.owners) / primary;
                const int banks = tail ? std::min(evicted, future * (tokens / BankRows)) : 0;
                const double unit = PrepareUnit(A3::prepare);
                const double ready = HelperReady(wave, tail, unit, A3::segment);
                const int prefix = Tiles(extent) - tail;
                const double work = (prefix - front) * unit + (summary ? prefix * A3::summary : 0);
                const int remaining = blocks - Tiles(extent);
                end[i] += A3::segment / 2 + std::max(work, ready) +
                          (remaining + (evicted - banks) * SpareTiles) * unit +
                          (summary ? (remaining + tail) * A3::summary : 0) + banks * A3::bank;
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

bool SupportsPrimary(int route, int heads, int primary)
{
    if (route == FLASH_KDA_CP_PAIRED) return primary == 24 || heads % (2 * primary) == 0;
    if (route == FLASH_KDA_CP_COLUMNS) return primary == 24 || (primary == 16 && heads % primary == 0);
    return true;
}

void Select(const Partition &p, const FlashKdaCpShape &shape, bool singleHost, Plan &out)
{
    double best = std::numeric_limits<double>::infinity();
    auto offer = [&](int route, bool local) {
        for (int main : {16, 20, 24}) {
            if (!SupportsPrimary(route, shape.heads, main)) continue;
            const double time = route == FLASH_KDA_CP_SCAN ?
                Scan(p, shape.heads, shape.tokens, main) : Direct(p, shape.heads, route, local, main);
            if (time >= best) continue;
            best = time;
            out.route = route;
            out.primary = main;
            out.localFirst = local;
        }
    };
    if (singleHost) {
        offer(FLASH_KDA_CP_DIRECT, false);
        offer(FLASH_KDA_CP_DIRECT, true);
        if (p.aligned) {
            offer(FLASH_KDA_CP_PAIRED, false);
            offer(FLASH_KDA_CP_PAIRED, true);
            offer(FLASH_KDA_CP_COLUMNS, false);
        }
    }
    offer(FLASH_KDA_CP_SCAN, false);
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
    return true;
}
} // namespace FlashKdaCp::Host