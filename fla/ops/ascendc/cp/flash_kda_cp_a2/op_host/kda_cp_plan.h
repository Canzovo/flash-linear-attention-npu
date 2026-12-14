/**
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLA_FLASH_KDA_CP_A2_OP_HOST_KDA_CP_PLAN_H
#define FLA_FLASH_KDA_CP_A2_OP_HOST_KDA_CP_PLAN_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// CPU-side planning only. The enums below are neither public exchangeMode values
// nor tiling keys. Session validation and template selection belong to the caller.
namespace kda_cp {
constexpr int32_t kMaxCp = 128;
constexpr int32_t kMaxHeads = 128;
constexpr int32_t kMaxGroups = 20;
constexpr uint64_t kKiB = 1024;
constexpr uint64_t kPoolLimit = 16 * 1024 * kKiB;
constexpr uint64_t kControlBytes = 1024 * kKiB;
constexpr uint64_t kGroupBytes = 768 * kKiB;
constexpr uint64_t kBoundaryOffset = 64 * kKiB;
constexpr uint64_t kIndexOffset = 320 * kKiB;
constexpr uint64_t kStateBytes = 128 * 128 * sizeof(float);
constexpr uint64_t kTransformBytes = 2 * kStateBytes;
constexpr uint64_t kSignalBytes = 256;
static_assert(kControlBytes + kMaxGroups * kGroupBytes <= kPoolLimit);
static_assert(kStateBytes == 64 * kKiB);

enum class Layout { Contiguous, Zigzag };
enum class Route { Relay, CutQuarter, CutHalf, Tree };
enum class Packet { RelayH, UpF, DownH };

struct Options {
    int32_t cp = 0;
    int32_t rank = 0;
    int32_t bt = 32;
    int32_t hv = 0;
    int32_t hk = 0;
    int32_t headCapacity = 0; // 0 uses the current HV for a one-off plan
    int32_t cores = kMaxGroups;
    int32_t commGroups = 0;
    Layout layout = Layout::Contiguous;
    bool compatibility = false;
    bool nativeOutOnly = true;
    Route route = Route::Relay;
    std::vector<Route> routes; // optional, indexed by original global sequence
    std::vector<int32_t> rankToPe; // empty for structural planning without a session
    uint64_t arenaBudget = kPoolLimit;
};

struct Part {
    int32_t id;
    int32_t side;
    int64_t globalBegin;
    int32_t firstSegment;
    int32_t numSegments;
    int32_t firstChunk;
    int32_t chunks;
    int32_t pre;
    int32_t post;
    int64_t preConvTokens;
};

struct Segment {
    int64_t sequence;
    int32_t part;
    int32_t side;
    int32_t token;
    int32_t length;
    int32_t firstChunk;
    int32_t chunks;
    int32_t chainBegin;
    int32_t chainEnd;
    int32_t prefixChunks;
    Route route;
};

struct SegmentIndex {
    int32_t token;
    int32_t length;
    int32_t firstChunk;
    int32_t chunks;
};
static_assert(sizeof(SegmentIndex) == 16);
constexpr size_t kIndexBatch = 256 * kKiB / sizeof(SegmentIndex);

struct Chunk {
    int32_t segment;
    int32_t within;
    int32_t token;
    int32_t valid;
    int64_t globalToken;
};

struct Work {
    int32_t segment;
    int32_t valueHead;
    int32_t keyHead;
    int32_t group;
    uint64_t workspaceOffset;
};

struct Peer {
    int32_t part;
    int32_t rank;
    int32_t side;
    int32_t pe; // -1 if rankToPe was not supplied
};

struct Edge {
    int64_t sequence;
    int32_t chainBegin;
    int32_t chainEnd;
    Peer src;
    Peer dst;
    Packet packet;
    int32_t depth;
    int32_t rx;     // receiver's payload and READY slot
    int32_t credit; // sender's separate ACK slot
};

struct Arena {
    int32_t depth = 0;
    int32_t window = 0;
    uint64_t slotBytes = 0;
    uint64_t usedBytes = 0;
};

struct Mailbox {
    // Byte offsets are relative to each peer's own symmetric base.
    uint64_t tx;
    uint64_t rx;
    uint64_t ready;
    uint64_t credit;
    uint64_t payloadBytes;
    int32_t generation; // within an epoch, never a substitute for the full tag
};

struct Plan {
    int32_t cp = 0;
    int32_t rank = 0;
    int32_t bt = 0;
    int32_t hv = 0;
    int32_t hk = 0;
    int32_t partLength = 0;
    int32_t chunks = 0;
    int32_t groups = 0;
    int32_t blockDim = 0;
    uint64_t workItems = 0;
    uint64_t workspaceBytes = 0;
    bool exchange = false; // group-wide, including ranks with no local edges
    Arena arena;
    std::vector<int32_t> localCu;
    std::vector<Part> parts;
    std::vector<Segment> segments;
    std::vector<Edge> edges; // only incident edges, loopback appears once

    int32_t KeyHead(int32_t valueHead) const
    {
        return valueHead >= 0 && valueHead < hv ? valueHead / (hv / hk) : -1;
    }

    // Initial CG=1 grid-stride assignment. A ticket waits for its dependencies
    // without holding this group's scratch space or preventing other ready work.
    bool WorkAt(uint64_t index, Work& result) const
    {
        if (index >= workItems) {
            return false;
        }
        const int32_t head = static_cast<int32_t>(index % hv);
        const int32_t group = static_cast<int32_t>(index % groups);
        result = {static_cast<int32_t>(index / hv), head, KeyHead(head), group, kControlBytes + group * kGroupBytes};
        return true;
    }

    // No table proportional to tokens, chunks x HV or segments x HV.
    bool ChunkAt(int32_t index, Chunk& result) const
    {
        if (index < 0 || index >= chunks) {
            return false;
        }
        auto next = std::upper_bound(segments.begin(), segments.end(), index,
                                     [](int32_t i, const Segment& s) { return i < s.firstChunk; });
        const Segment& s = *--next;
        const int32_t within = index - s.firstChunk;
        const int32_t offset = within * bt;
        const int32_t token = s.token + offset;
        const int64_t globalToken = parts[s.side].globalBegin + (token - s.side * partLength);
        result = {static_cast<int32_t>(next - segments.begin()), within, token,
                  std::min(bt, s.length - offset), globalToken};
        return true;
    }

    // Fill one reusable control page. Caller retires readers before the next batch.
    size_t WriteIndices(size_t first, SegmentIndex* dest, size_t capacity) const
    {
        if (dest == nullptr || first >= segments.size()) {
            return 0;
        }
        const size_t count = std::min({capacity, kIndexBatch, segments.size() - first});
        for (size_t i = 0; i < count; ++i) {
            const auto& s = segments[first + i];
            dest[i] = {s.token, s.length, s.firstChunk, s.chunks};
        }
        return count;
    }

    bool MailboxAt(size_t edgeIndex, int32_t head, Mailbox& result) const
    {
        if (edgeIndex >= edges.size() || head < 0 || head >= hv || arena.window == 0) {
            return false;
        }
        const auto& e = edges[edgeIndex];
        const int32_t d = arena.depth;
        const uint64_t slot = (head % arena.window) * arena.slotBytes;
        const uint64_t stride = arena.window * arena.slotBytes;
        const uint64_t src = e.src.side * stride + slot;
        const uint64_t dst = e.dst.side * stride + slot;
        const uint64_t tx = d * kTransformBytes + kStateBytes;
        const uint64_t signals = tx + (d == 0 ? kStateBytes : kTransformBytes);
        result = {src + tx, dst + e.rx * kTransformBytes, dst + signals + e.rx * kSignalBytes,
                  src + signals + (d + 1 + e.credit) * kSignalBytes,
                  e.packet == Packet::UpF ? kTransformBytes : kStateBytes, head / arena.window};
        return true;
    }
};

namespace detail {
inline bool KnownRoute(Route route)
{
    return route == Route::Relay || route == Route::CutQuarter || route == Route::CutHalf || route == Route::Tree;
}

inline bool Validate(const std::vector<int64_t>& cu, const Options& o, std::string& error)
{
    if (o.cp < (o.compatibility ? 1 : 2) || o.cp > kMaxCp || o.rank < 0 || o.rank >= o.cp) {
        error = "cp or rank outside the process group domain";
    } else if (o.layout != Layout::Contiguous && o.layout != Layout::Zigzag) {
        error = "layout must be contiguous or zigzag";
    } else if ((o.bt != 32 && o.bt != 64) || (!o.compatibility && !o.nativeOutOnly && o.bt != 32)) {
        error = "BT must be 32 or 64 and native saved outputs require 32";
    } else if (o.hk < 1 || o.hv < o.hk || o.hv > kMaxHeads || o.hv % o.hk != 0) {
        error = "HV must be a positive multiple of HK and at most 128";
    } else if (o.headCapacity != 0 && (o.headCapacity < o.hv || o.headCapacity > kMaxHeads)) {
        error = "session headCapacity must cover HV and be at most 128";
    } else if (o.commGroups < 0 || o.commGroups > 1 || o.cores <= o.commGroups) {
        error = "reserve zero or one communication group and at least one compute group";
    } else if (cu.size() < 2 || cu.front() != 0 || cu.back() <= 0) {
        error = "cu_seqlens must start at zero and contain tokens";
    } else if (!KnownRoute(o.route) || (!o.routes.empty() && o.routes.size() != cu.size() - 1) ||
               !std::all_of(o.routes.begin(), o.routes.end(), KnownRoute)) {
        error = "invalid route or route table for global sequences";
    } else if (!o.rankToPe.empty() && o.rankToPe.size() != static_cast<size_t>(o.cp)) {
        error = "rankToPe must cover every group rank";
    } else {
        for (auto it = o.rankToPe.begin(); it != o.rankToPe.end(); ++it) {
            if (*it < 0 || std::find(o.rankToPe.begin(), it, *it) != it) {
                error = "rankToPe must have unique non-negative entries";
                return false;
            }
        }
        return true;
    }
    return false;
}

inline Peer Owner(int32_t part, const Options& o)
{
    const int32_t side = part >= o.cp;
    const int32_t rank = side == 0 ? part : 2 * o.cp - 1 - part;
    return {part, rank, side, o.rankToPe.empty() ? -1 : o.rankToPe[rank]};
}

struct Chain {
    int64_t sequence;
    int32_t begin;
    int32_t end;
    Route route;
};

inline Chain GetChain(const std::vector<int64_t>& cu, size_t i, const Options& o, int32_t length)
{
    const int32_t begin = static_cast<int32_t>(cu[i] / length);
    const int32_t end = static_cast<int32_t>((cu[i + 1] - 1) / length + 1);
    const Route route = o.routes.empty() ? o.route : o.routes[i];
    // CP1 zigzag hands H directly to the next local half with no SHMEM.
    return {static_cast<int64_t>(i), begin, end, o.cp == 1 || begin + 1 == end ? Route::Relay : route};
}

inline void AddPart(const std::vector<int64_t>& cu, const Options& o, int32_t side, Plan& p)
{
    const int32_t j = side == 0 ? o.rank : 2 * o.cp - 1 - o.rank;
    const int64_t begin = static_cast<int64_t>(j) * p.partLength;
    const int64_t end = begin + p.partLength;
    const int32_t base = static_cast<int32_t>(p.segments.size());
    const int32_t firstChunk = p.chunks;
    size_t i = static_cast<size_t>(std::upper_bound(cu.begin(), cu.end(), begin) - cu.begin() - 1);
    const int64_t preTokens = begin - cu[i];
    for (; cu[i] < end; ++i) {
        const int64_t lo = std::max(begin, cu[i]);
        const int64_t hi = std::min(end, cu[i + 1]);
        if (lo == hi) { // empty global sequence in a compatible context
            continue;
        }
        const Chain c = GetChain(cu, i, o, p.partLength);
        const int32_t length = static_cast<int32_t>(hi - lo);
        const int32_t count = 1 + (length - 1) / o.bt;
        int32_t prefix = 0;
        if (c.begin < j && j + 1 < c.end) {
            prefix = c.route == Route::CutHalf ? count / 2 : (c.route == Route::CutQuarter ? count / 4 : 0);
        }
        p.segments.push_back({c.sequence, j, side, p.localCu.back(), length, p.chunks, count,
                              c.begin, c.end, prefix, c.route});
        p.localCu.push_back(p.localCu.back() + length);
        p.chunks += count;
    }
    p.parts.push_back({j, side, begin, base, static_cast<int32_t>(p.segments.size()) - base,
                       firstChunk, p.chunks - firstChunk, j - p.segments[base].chainBegin,
                       p.segments.back().chainEnd - 1 - j, preTokens});
}

inline bool MakeArena(int32_t sides, bool tree, const Options& o, Arena& a)
{
    // Each multiplication is bounded by CP<=128, sides<=2, depth<=8 and window<=20.
    if (tree) {
        for (int32_t n = sides * o.cp - 1; n > 0; n /= 2) {
            ++a.depth;
        }
    }
    a.slotBytes = a.depth * kTransformBytes + kStateBytes + (tree ? kTransformBytes : kStateBytes) +
                  (2 * a.depth + 4) * kSignalBytes;
    const int32_t capacity = o.headCapacity == 0 ? o.hv : o.headCapacity;
    const uint64_t budget = std::min(kPoolLimit, o.arenaBudget);
    const int32_t slots = static_cast<int32_t>(budget / (sides * a.slotBytes));
    a.window = std::min({kMaxGroups, capacity, slots});
    a.usedBytes = sides * a.window * a.slotBytes;
    return a.window > 0;
}

// A depth belongs to a split of the real interval, without padding to a power of two.
inline void TreeEdges(const Chain& c, int32_t lo, int32_t hi, int32_t depth, bool dualH,
                      const Options& o, Plan& p)
{
    if (hi - lo < 2) {
        return;
    }
    const int32_t mid = (lo + hi) / 2;
    const Peer left = Owner(mid - 1, o);
    const Peer right = Owner(hi - 1, o);
    if (left.rank == o.rank || right.rank == o.rank) {
        const int32_t d = p.arena.depth;
        // A relay ending in the first leaf already owns its H slot. That leaf
        // receives no up-F, so down-H can safely occupy the first half of F[0].
        const int32_t rxH = dualH && left.part == c.begin ? 0 : d;
        p.edges.push_back({c.sequence, c.begin, c.end, left, right, Packet::UpF, depth, depth, d});
        p.edges.push_back({c.sequence, c.begin, c.end, right, left, Packet::DownH, depth, rxH, depth});
    }
    TreeEdges(c, lo, mid, depth + 1, dualH, o, p);
    TreeEdges(c, mid, hi, depth + 1, false, o, p);
}
} // namespace detail

// Input is global, host-readable cu_seqlens. A failed build leaves out unchanged.
inline bool BuildPlan(const std::vector<int64_t>& cu, const Options& o, Plan& out, std::string& error)
{
    error.clear();
    if (!detail::Validate(cu, o, error)) {
        return false;
    }
    const int32_t sides = o.layout == Layout::Zigzag ? 2 : 1;
    const int32_t parts = sides * o.cp;
    if (cu.back() < parts || cu.back() % parts != 0 || cu.back() / o.cp > std::numeric_limits<int32_t>::max()) {
        error = "cu_seqlens total must divide evenly into nonempty parts and local offsets must fit int32";
        return false;
    }

    Plan p;
    p.cp = o.cp;
    p.rank = o.rank;
    p.bt = o.bt;
    p.hv = o.hv;
    p.hk = o.hk;
    p.partLength = static_cast<int32_t>(cu.back() / parts);
    std::vector<detail::Chain> chains; // at most one crossing per logical cut
    std::array<bool, 2 * kMaxCp> relayDest{};
    bool tree = false;
    for (size_t i = 0; i + 1 < cu.size(); ++i) {
        if (cu[i + 1] > cu.back() || cu[i] > cu[i + 1] || (!o.compatibility && cu[i] == cu[i + 1])) {
            error = "cu_seqlens must be ordered and native sequences must be nonempty";
            return false;
        }
        if (cu[i] == cu[i + 1]) {
            continue;
        }
        const auto c = detail::GetChain(cu, i, o, p.partLength);
        if (c.end > c.begin + 1) {
            chains.push_back(c);
            if (c.route == Route::Tree) {
                tree = true;
            } else {
                relayDest[c.end - 1] = true;
            }
        }
    }
    p.exchange = !chains.empty() && o.cp > 1;
    if (p.exchange && !detail::MakeArena(sides, tree, o, p.arena)) {
        error = "arenaBudget cannot hold one head window per side";
        return false;
    }
    p.localCu.push_back(0);
    for (int32_t side = 0; side < sides; ++side) {
        detail::AddPart(cu, o, side, p);
    }
    for (const auto& c : chains) {
        if (c.route == Route::Tree) {
            detail::TreeEdges(c, c.begin, c.end, 0, relayDest[c.begin], o, p);
            continue;
        }
        for (int32_t j = c.begin; j + 1 < c.end; ++j) {
            const Peer src = detail::Owner(j, o);
            const Peer dst = detail::Owner(j + 1, o);
            if (src.rank == o.rank || dst.rank == o.rank) {
                p.edges.push_back({c.sequence, c.begin, c.end, src, dst, Packet::RelayH, 0,
                                   p.arena.depth, p.arena.depth});
            }
        }
    }
    // Each local segment has at least one token. Counts fit int32 and work fits uint64.
    p.workItems = static_cast<uint64_t>(p.segments.size()) * o.hv;
    p.groups = static_cast<int32_t>(std::min<uint64_t>(p.workItems, std::min(kMaxGroups, o.cores - o.commGroups)));
    p.blockDim = p.groups + o.commGroups;
    p.workspaceBytes = kControlBytes + p.groups * kGroupBytes;
    out = std::move(p);
    return true;
}
} // namespace kda_cp
#endif
