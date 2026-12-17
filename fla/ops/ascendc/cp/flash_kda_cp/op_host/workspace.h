// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

// One symmetric address space per collective session. The route mask is
// derived from every plan in the session, never from rank-local tensor data.
namespace {
constexpr size_t PrepBytes = KdaPrepare::Arch22::GroupBytes;
constexpr size_t SeedOffset = ArenaGroups * sizeof(ScanGroup);
constexpr size_t HelperOffset = SeedOffset + sizeof(Summary);
constexpr size_t EyeOffset = HelperOffset + HELPERS * sizeof(PrepHelper);
constexpr size_t TreeOffset = EyeOffset + STREAM_BYTES;
constexpr size_t RoundUp(size_t n, size_t a) { return (n + a - 1) / a * a; }
constexpr int Route(int scan) { return scan < 3 ? (1 << (scan - 1)) : 4; }
struct SessionPlan {
    int mask, levels;
    size_t slots, shift, direct, stride, channels, bytes, heap;
};
SessionPlan session{};
uint8_t* local = nullptr;
size_t localBytes = 0;
bool currentPipeline = false;
int currentPrimary = TEST_GROUPS;
int currentScan = 0, currentHeads = 0, currentTokens = 0;

SessionPlan Symmetric(int world, int mask)
{
    int levels = 0;
    if (mask & 2) {
        levels = LEVELS; // C2 reserves disjoint local and root levels.
    } else if (mask & 1) {
        while ((1 << levels) < world - 1) ++levels;
    }
    size_t slots = 4ULL * levels * LANE_BYTES;
    size_t shift = (mask & 3) ? 2ULL * LANE_BYTES : 0;
    size_t direct = (mask & 4) ? 4ULL * LANE_BYTES : 0;
    size_t stride = RoundUp(slots + shift + direct, 512);
    size_t channels = RoundUp(TreeOffset + ((mask & 2) ? TEST_GROUPS * sizeof(TreeScratch) : 0), 4096);
    size_t bytes = channels + ArenaGroups * stride;
    return {mask, levels, slots, shift, direct, stride, channels, bytes, RoundUp(bytes, ACLSHMEM_PAGE_SIZE)};
}

// The two passes must consume exactly the same offsets. The first pass
// computes the extent without forming a pointer. The second binds local GM.
struct Region {
    uint8_t* base;
    size_t next = 0;
    bool valid = true;
    template<class T> void take(T*& address, size_t count)
    {
        if (!valid || count > (SIZE_MAX - next) / sizeof(T)) {
            valid = false;
            return;
        }
        address = base ? reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base + next)) : nullptr;
        next += sizeof(T) * count;
        valid = (next % 512 == 0);
    }
};

size_t BindRegions(uint8_t* base, int primary, int main, int capacity, int helpers, ScanCache* desc, uint8_t** aux)
{
    Region mem{base};
    for (int i = 0; i < primary; ++i) {
        auto& v = desc[i];
        auto* c = arena + session.channels + i * session.stride;
        v.mainTiles = main;
        v.slots = reinterpret_cast<decltype(v.slots)>(reinterpret_cast<uintptr_t>(c));
        v.shift = reinterpret_cast<decltype(v.shift)>(reinterpret_cast<uintptr_t>(c + session.slots));
        v.cutChannel = reinterpret_cast<decltype(v.cutChannel)>(reinterpret_cast<uintptr_t>(c + session.slots + session.shift));
        mem.take(v.prepare, PrepBytes);
        mem.take(v.gk, K * capacity);
        mem.take(v.w, TILE * capacity);
        mem.take(v.u, TILE * capacity);
        mem.take(v.kg, TILE * capacity);
        mem.take(v.aqk, FlashKdaCp::BT * FlashKdaCp::BT * capacity);
        mem.take(v.qg, TILE);
        mem.take(v.shadow, K * K);
        mem.take(v.x, TILE);
        mem.take(v.product, TILE);
        mem.take(v.delta, K * K);
        if (session.direct) mem.take(v.turn, STATE_BYTES);
    }
    for (int i = 0; i < helpers; ++i) mem.take(aux[i], PrepBytes);
    return mem.valid ? mem.next : 0;
}
}

// Called with the stream drained, after the CPU plan is known. A window
// may contain two heads, two halves of a streamed head pair, or a main
// segment and one concurrently live prefetch prefix.
extern "C" int kda_reserve_plan(int primary, int scan, int heads, int tokens, int longest, int single,
                                 int summary, bool pipeline, uint64_t* result)
{
#ifdef FLA_CP_MIX
    if ((primary != 16 && primary != 20 && primary != 24) || heads < primary ||
        heads > 128 || heads % 8 || (scan == 5 && primary != 16) ||
        (scan == 6 && (primary == 20 || (primary == 16 && heads % 16))) ||
        (scan == 4 && primary != 24 && heads % (2 * primary))) return -1;
    const int configured = ArenaGroups - primary;
#else
    if (primary != TEST_GROUPS || (heads != 32 && heads != 64 && heads != 96)) return -1;
    const int configured = HELPERS;
#endif
    if (pipeline && scan != 1) return -1;
    if (!arena || scan < 1 || scan > 6 || !(session.mask & Route(scan)) || !result ||
        tokens < 1 || tokens > 16384 ||
        longest < 1 || longest > tokens || (single != (tokens == longest))) return -1;
    int tiles = (longest + FlashKdaCp::BT - 1) / FlashKdaCp::BT;
    int main = tiles < CACHE_TILES ? tiles : CACHE_TILES;
    int capacity = tiles;
    int helpers = configured;
    if (scan == 4) {
        if (longest % (2 * FlashKdaCp::BT) || 2 * tiles > DIRECT_TOKENS / FlashKdaCp::BT) return -1;
        capacity = 2 * tiles;
    } else if (scan == 5) {
        capacity = 64 + (tiles < 64 ? tiles : 64);
        helpers = 0;
    } else if (scan >= 3) {
        if (capacity > DIRECT_TOKENS / FlashKdaCp::BT) capacity = DIRECT_TOKENS / FlashKdaCp::BT;
    } else if (tiles > CACHE_TILES) {
        capacity = DIRECT_TOKENS / FlashKdaCp::BT;
        if (!single || tokens < DIRECT_TOKENS) helpers = 0;
    } else if (single) {
        auto use = (scan == 2 || summary) ? PrepUse::Summary : PrepUse::Entry;
        auto split = PlanPrepare(tokens, heads, primary, configured, use, true, pipeline);
        capacity += split.front / FlashKdaCp::BT;
        if (!split.tail) helpers = 0;
    } else {
        helpers = 0;
    }
    if (capacity <= 0 || capacity > DIRECT_TOKENS / FlashKdaCp::BT) return -1;
    ScanCache views[ArenaGroups]{};
    uint8_t* aux[HELPERS ? HELPERS : 1]{};
    const auto bytes = BindRegions(nullptr, primary, main, capacity, helpers, views, aux);
    if (!bytes) return -2;
    currentScan = 0;
    if (localBytes != bytes) {
        if (local && aclrtFree(local)) return -3;
        localBytes = 0;
        local = nullptr;
        void* next = nullptr;
        int rc = aclrtMalloc(&next, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (rc) return rc;
        local = static_cast<uint8_t*>(next);
        localBytes = bytes;
    }
    if (BindRegions(local, primary, main, capacity, helpers, views, aux) != bytes) return -4;
    for (int i = 0; i < primary; ++i) {
        int rc = aclrtMemcpy(arena + i * sizeof(ScanGroup), sizeof(ScanCache), views + i,
                             sizeof(ScanCache), ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc) return rc;
    }
    for (int i = 0; i < HELPERS; ++i) {
        int rc = aclrtMemcpy(arena + HelperOffset + i * sizeof(PrepHelper), sizeof(uint8_t*),
                             aux + i, sizeof(uint8_t*), ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc) return rc;
    }
    result[0] = bytes;
    result[1] = session.bytes;
    result[2] = session.heap;
    result[3] = ACLSHMEM_EXTRA_SIZE;
    result[4] = capacity;
    result[5] = helpers;
    result[6] = session.levels;
    result[7] = session.stride;
    currentPipeline = pipeline;
    currentPrimary = primary;
    currentHeads = heads;
    currentTokens = tokens;
    currentScan = scan;
    return 0;
}

extern "C" int kda_reserve_mix(int primary, int scan, int heads, int tokens, int longest, int single,
                                int summary, uint64_t* result)
{
    return kda_reserve_plan(primary, scan, heads, tokens, longest, single, summary, false, result);
}

extern "C" int kda_reserve(int scan, int heads, int tokens, int longest, int single, int summary,
                            uint64_t* result)
{
    return kda_reserve_mix(TEST_GROUPS, scan, heads, tokens, longest, single, summary, result);
}
