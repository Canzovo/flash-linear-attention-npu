// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Ascend C launch implementation. One session per process. The caller owns tensors and stream.
#include <cstring>
#include "acl/acl.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"
#include "../op_kernel/c3.h"
#ifdef FLA_CP_MIX
#include "launch_variant.h"
#endif

#ifdef FLA_CP_MR_EXPERIMENT
namespace FlashKdaCp {
template<int RouteId, int Primary, PrepPolicy Policy>
void LaunchMr(const ForwardArgs &a);
template<int RouteId, int Primary, PrepPolicy Policy>
void LaunchRev2(const ForwardArgs &a);
template<int RouteId, int Primary, PrepPolicy Policy>
void LaunchRev3(const ForwardArgs &a);
template<int RouteId, int Primary, PrepPolicy Policy>
void LaunchRev4(const ForwardArgs &a);
template<int RouteId, int Primary, PrepPolicy Policy>
void LaunchRev5(const ForwardArgs &a);
}
int mrChoice=0;
#define useMr (mrChoice==1)
extern "C" void FlashKdaCpTestSelect(int mr) { mrChoice=mr; }
#endif

using namespace FlashKdaCp;
namespace {
uint8_t* arena = nullptr;
uint64_t ffts = 0;
int nextEpoch = 0;
#ifndef FLA_CP_DYNAMIC
constexpr size_t HEAP_BYTES = (TEST_SCAN ? (TEST_PREP_HELPERS == 8 ? 196ULL : 192ULL) : 64ULL) << 20;
constexpr size_t BYTES_PER_GROUP = TEST_SCAN ? sizeof(ScanGroup) +
    (TEST_SCAN == 2 ? sizeof(TreeScratch) : 0) : GROUP_BYTES;
#endif
static_assert(TEST_GROUPS > 0 && TEST_GROUPS <= MAX_GROUPS);
constexpr int HELPERS = TEST_PREP_HELPERS;
static_assert(HELPERS == 0 || ((HELPERS == 4 || HELPERS == 8) && TEST_SCAN != 0 && TEST_GROUPS == HELPERS * FANOUT));
#ifdef FLA_CP_COLUMNS
constexpr size_t COLUMN_EYE_BYTES = FlashKdaCp::BT * FlashKdaCp::BT * sizeof(uint16_t);
#else
constexpr size_t COLUMN_EYE_BYTES = 0;
#endif
#ifndef FLA_CP_DYNAMIC
constexpr size_t ALLOCATION = COLUMN_EYE_BYTES + TEST_GROUPS * BYTES_PER_GROUP + HELPERS * sizeof(PrepHelper) +
                              (TEST_SCAN ? sizeof(Summary) : 0);
static_assert(ALLOCATION < HEAP_BYTES);
#endif
static_assert(TEST_GROUPS + HELPERS <= 24);
}

#ifdef FLA_CP_DYNAMIC
#include "plan.h"
static_assert(sizeof(View) == Host::HeaderWords * sizeof(int32_t));
static_assert(sizeof(Links) == 2 * Host::Levels * sizeof(int32_t));
static_assert(MAX_SEGMENTS == Host::MaxSegments && LEVELS == Host::Levels);
#include "workspace.h"
#endif

#ifdef FLA_CP_FAMILY
constexpr bool FAMILY = true;
static_assert(TEST_SCAN == 2 && TEST_CUT_PARTS == 2 && EARLY_WEIGHTS && OVERLAP_SCAN);
extern "C" size_t kda_family_bytes()
{
#ifdef FLA_CP_DYNAMIC
    return session.bytes + localBytes;
#else
    return ALLOCATION;
#endif
}
#else
constexpr bool FAMILY = false;
#endif

#if (TEST_SCAN == 3 || defined(FLA_CP_FAMILY)) && TEST_CUT_PARTS == 2 && TEST_SCAN_PIPELINE == 2
extern "C" int kda_whole_cut()
{
    return 1;
}
#endif

#ifdef FLA_CP_PAIR
// Separate template for two complete heads per worker. The host verifies
// the alignment and capacity of every partition before selecting this path.
extern "C" int kda_pair_tiles()
{
    return DIRECT_TOKENS / FlashKdaCp::BT;
}
#endif

#ifdef FLA_CP_COLUMNS
extern "C" int kda_column_tiles()
{
    return DIRECT_TOKENS / FlashKdaCp::BT;
}
#endif

#ifdef FLA_CP_DYNAMIC
extern "C" int kda_open(int rank, int world, const char* endpoint, int routes)
#else
extern "C" int kda_init(int rank, int world, const char* endpoint)
#endif
{
    if constexpr (HELPERS == 8) {
        int32_t device = -1;
        int64_t cube = 0, vec = 0;
        if (aclrtGetDevice(&device) != ACL_SUCCESS ||
            aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube) != ACL_SUCCESS ||
            aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vec) != ACL_SUCCESS ||
            cube < TEST_GROUPS + HELPERS || vec < 2 * (TEST_GROUPS + HELPERS)) {
            return -3;
        }
    }
    aclshmemx_init_attr_t attr{};
    if (arena || !endpoint || std::strlen(endpoint) >= sizeof(attr.ip_port) ||
        world < 2 || world > 128 || rank < 0 || rank >= world) {
        return -1;
    }
    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    uid.my_pe = attr.my_pe = rank;
    uid.n_pes = attr.n_pes = world;
    attr.comm_args = &uid;
    std::strcpy(attr.ip_port, endpoint);
#ifdef FLA_CP_DYNAMIC
    if (routes <= 0 || routes > 7) return -1;
    session = Symmetric(world, routes);
    attr.local_mem_size = session.heap;
    const auto ALLOCATION = session.bytes;
#else
    attr.local_mem_size = HEAP_BYTES;
#endif
    attr.option_attr = {int((1 << 16) + sizeof(attr)), ACLSHMEM_DATA_OP_MTE, 30, 30, 30};
    int rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    if (rc) {
        return rc;
    }
    arena = static_cast<uint8_t*>(aclshmem_calloc(1, ALLOCATION));
    if (!arena) {
        aclshmem_finalize();
        return -2;
    }
    if constexpr (TEST_SCAN) {
        float eye[K * K] = {};
        for (int i = 0; i < K; ++i) {
            eye[i * (K + 1)] = 1.0f;
        }
        auto* seed = reinterpret_cast<Summary*>(arena + ArenaGroups * sizeof(ScanGroup));
        rc = aclrtMemcpy(seed->a, sizeof(eye), eye, sizeof(eye), ACL_MEMCPY_HOST_TO_DEVICE);
#ifdef FLA_CP_COLUMNS
        if (!rc) {
            constexpr int rows = FlashKdaCp::BT;
            uint16_t identity[rows * rows] = {};
            for (int i = 0; i < rows; ++i) {
                identity[i * (rows + 1)] = 0x3f80;
            }
#ifdef FLA_CP_DYNAMIC
            constexpr auto eyeOffset = EyeOffset;
#else
            constexpr auto eyeOffset = ALLOCATION - COLUMN_EYE_BYTES;
#endif
            rc = aclrtMemcpy(arena + eyeOffset, COLUMN_EYE_BYTES, identity, COLUMN_EYE_BYTES,
                             ACL_MEMCPY_HOST_TO_DEVICE);
        }
#endif
        if (rc) {
            aclshmem_free(arena);
            arena = nullptr;
            aclshmem_finalize();
            return rc;
        }
    }
    ffts = util_get_ffts_config();
#ifdef FLA_CP_SESSION
    rc = InitSessionBanks();
    if (rc) {
        if (local) aclrtFree(local);
        local = nullptr;
        localBytes = 0;
        aclshmem_free(arena);
        arena = nullptr;
        aclshmem_finalize();
        return rc;
    }
#endif
    nextEpoch = 1;
    return 0;
}

#ifdef FLA_CP_DYNAMIC
extern "C" int kda_init(int rank, int world, const char* endpoint)
{
    return kda_open(rank, world, endpoint, 7);
}
#endif

#ifdef FLA_CP_MIX
template<int Primary, PrepPolicy Policy>
static int LaunchMix(uint64_t key, const ForwardArgs &args)
{
    constexpr unsigned aux = ArenaGroups - Primary;
    constexpr unsigned split = static_cast<unsigned>(Policy);
    if (key == GET_TPL_TILING_KEY(TEST_GATE, FLASH_KDA_CP_SCAN, aux, split)) {
#ifdef FLA_CP_MR_EXPERIMENT
        if (useMr) {
            if constexpr ((Primary == 16 && Policy == PrepPolicy::Lookahead) || (Primary == 24 && Policy == PrepPolicy::None)) {
                LaunchMr<FLASH_KDA_CP_SCAN, Primary, Policy>(args);
            } else return -1;
        } else
#endif
        { LaunchVariant<FLASH_KDA_CP_SCAN, Primary, Policy>(args); }
    } else if (key == GET_TPL_TILING_KEY(TEST_GATE, FLASH_KDA_CP_DIRECT, aux, split)) {
        LaunchVariant<FLASH_KDA_CP_DIRECT, Primary, Policy>(args);
    } else if (key == GET_TPL_TILING_KEY(TEST_GATE, FLASH_KDA_CP_PAIRED, aux, split)) {
        LaunchVariant<FLASH_KDA_CP_PAIRED, Primary, Policy>(args);
    } else if constexpr (Primary != 20) {
        if (key != GET_TPL_TILING_KEY(TEST_GATE, FLASH_KDA_CP_COLUMNS, aux, split)) return -1;
        LaunchVariant<FLASH_KDA_CP_COLUMNS, Primary, Policy>(args);
    } else {
        return -1;
    }
    ++nextEpoch;
    return 0;
}

template<int Primary>
static int LaunchAssisted(uint64_t key, const ForwardArgs &args)
{
    if constexpr (Primary == 16) {
        if (currentSplit == PrepPolicy::Lookahead) {
            constexpr unsigned split = static_cast<unsigned>(PrepPolicy::Lookahead);
            if (key != GET_TPL_TILING_KEY(TEST_GATE, FLASH_KDA_CP_SCAN, ArenaGroups - Primary, split)) return -1;
#ifdef FLA_CP_MR_EXPERIMENT
            if (useMr) {
                LaunchMr<FLASH_KDA_CP_SCAN, Primary, PrepPolicy::Lookahead>(args);
            } else
#endif
            { LaunchVariant<FLASH_KDA_CP_SCAN, Primary, PrepPolicy::Lookahead>(args); }
            ++nextEpoch;
            return 0;
        }
        if (currentSplit == PrepPolicy::Shared) {
            constexpr unsigned split = static_cast<unsigned>(PrepPolicy::Shared);
            if (key != GET_TPL_TILING_KEY(TEST_GATE, FLASH_KDA_CP_COLUMNS, ArenaGroups - Primary, split)) return -1;
            LaunchVariant<FLASH_KDA_CP_COLUMNS, Primary, PrepPolicy::Shared>(args);
            ++nextEpoch;
            return 0;
        }
    }
    switch (currentSplit) {
        case PrepPolicy::Floor: return LaunchMix<Primary, PrepPolicy::Floor>(key, args);
        case PrepPolicy::Ceil: return LaunchMix<Primary, PrepPolicy::Ceil>(key, args);
        case PrepPolicy::Mixed: return LaunchMix<Primary, PrepPolicy::Mixed>(key, args);
        case PrepPolicy::Pipeline: return LaunchMix<Primary, PrepPolicy::Pipeline>(key, args);
        default: return -1;
    }
}
#endif

extern "C" int kda_forward(aclrtStream stream, int heads, uint32_t gate, uint32_t scan,
                           uint8_t* q, uint8_t* k,
                           uint8_t* v, uint8_t* g, uint8_t* beta, uint8_t* aLog, uint8_t* out, uint8_t* meta)
{
#ifdef FLA_CP_DYNAMIC
    if (!local || currentScan != int(scan) || currentHeads != heads || currentTokens == 0) return -1;
#endif
    if (!arena || !stream || !q || !k || !v || !g || !beta || !aLog || !out || !meta ||
        heads <= 0 || heads > 128 || nextEpoch > 0xffffff || gate > 2 ||
        scan == 5 || scan > 6) {
        return -1;
    }
#ifdef FLA_CP_MIX
    const ForwardArgs args{stream, ffts, arena, q, k, v, g, beta, aLog, out, meta, nextEpoch};
    const auto key = GET_TPL_TILING_KEY(gate, scan, static_cast<unsigned>(ArenaGroups - currentPrimary),
                                        static_cast<unsigned>(currentSplit));
#ifdef FLA_CP_MR_EXPERIMENT
    if (mrChoice>=2) {
        if (scan!=FLASH_KDA_CP_SCAN) return -1;
        ++nextEpoch;
        if (mrChoice==2 && currentPrimary==16 && currentSplit==PrepPolicy::Lookahead) {
            LaunchRev2<FLASH_KDA_CP_SCAN,16,PrepPolicy::Lookahead>(args);
            return 0;
        }
        if (mrChoice==2 && currentPrimary==24 && currentSplit==PrepPolicy::None) {
            LaunchRev2<FLASH_KDA_CP_SCAN,24,PrepPolicy::None>(args);
            return 0;
        }
        if (mrChoice==3 && currentPrimary==16 && currentSplit==PrepPolicy::Lookahead) {
            LaunchRev3<FLASH_KDA_CP_SCAN,16,PrepPolicy::Lookahead>(args);
            return 0;
        }
        if (mrChoice==3 && currentPrimary==24 && currentSplit==PrepPolicy::None) {
            LaunchRev3<FLASH_KDA_CP_SCAN,24,PrepPolicy::None>(args);
            return 0;
        }
        if (mrChoice==4 && currentPrimary==16 && currentSplit==PrepPolicy::Lookahead) {
            LaunchRev4<FLASH_KDA_CP_SCAN,16,PrepPolicy::Lookahead>(args);
            return 0;
        }
        if (mrChoice==4 && currentPrimary==24 && currentSplit==PrepPolicy::None) {
            LaunchRev4<FLASH_KDA_CP_SCAN,24,PrepPolicy::None>(args);
            return 0;
        }
        if (mrChoice==5 && currentPrimary==16 && currentSplit==PrepPolicy::Lookahead) {
            LaunchRev5<FLASH_KDA_CP_SCAN,16,PrepPolicy::Lookahead>(args);
            return 0;
        }
        if (mrChoice==5 && currentPrimary==24 && currentSplit==PrepPolicy::None) {
            LaunchRev5<FLASH_KDA_CP_SCAN,24,PrepPolicy::None>(args);
            return 0;
        }
        return -1;
    }
#endif
    if (currentPrimary == 24) return LaunchMix<24, PrepPolicy::None>(key, args);
    if (currentPrimary == 20) return LaunchAssisted<20>(key, args);
    return LaunchAssisted<16>(key, args);
#else
#ifdef FLA_CP_COLUMNS
    if (scan == 6 && gate == TEST_GATE && (heads == 32 || heads == 64 || heads == 96)) {
        const auto key = GET_TPL_TILING_KEY(gate, scan, HELPERS);
        if (key != GET_TPL_TILING_KEY(TEST_GATE, 6, HELPERS)) {
            return -1;
        }
        KdaCpColumns<TEST_GATE><<<TEST_GROUPS + HELPERS, nullptr, stream>>>(
            ffts, arena, q, k, v, g, beta, aLog, out, meta, nextEpoch++);
        return 0;
    }
#endif
#ifdef FLA_CP_PAIR
    if (scan == 4 && gate == TEST_GATE && (heads == 32 || heads == 64 || heads == 96)) {
        const auto key = GET_TPL_TILING_KEY(gate, scan, HELPERS);
        if (key != GET_TPL_TILING_KEY(TEST_GATE, 4, HELPERS)) {
            return -1;
        }
        KdaCpScan<TEST_GATE, 0, true, HELPERS, true>
            <<<TEST_GROUPS + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta,
                                                         nextEpoch++, TEST_GROUPS);
        return 0;
    }
#endif
    if (scan != TEST_SCAN && !(TEST_SCAN == 2 && scan == 1) && !(FAMILY && scan == 3)) {
        return -1;
    }
    const auto key = GET_TPL_TILING_KEY(gate, scan, HELPERS);
    if (key != GET_TPL_TILING_KEY(TEST_GATE, TEST_SCAN, HELPERS) &&
        !(TEST_SCAN == 2 && key == GET_TPL_TILING_KEY(TEST_GATE, 1, HELPERS)) &&
        !(FAMILY && key == GET_TPL_TILING_KEY(TEST_GATE, 3, HELPERS))) {
        return -1;
    }
    const int groups = heads < TEST_GROUPS ? heads : TEST_GROUPS;
    const int epoch = nextEpoch++;
    if constexpr (FAMILY) {
        if (key == GET_TPL_TILING_KEY(TEST_GATE, 3, HELPERS)) {
            KdaCpScan<TEST_GATE, 0, true, HELPERS>
                <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
            return 0;
        }
    }
    if constexpr (TEST_SCAN == 2) {
        if (key == GET_TPL_TILING_KEY(TEST_GATE, 2, HELPERS)) {
            KdaCpScan<TEST_GATE, TEST_GROUPS, false, HELPERS>
                <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
        } else {
            KdaCpScan<TEST_GATE, 0, false, HELPERS>
                <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
        }
    } else if constexpr (TEST_SCAN) {
        KdaCpScan<TEST_GATE, 0, TEST_SCAN == 3, HELPERS>
            <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
    } else {
        KdaC0<TEST_GATE><<<groups, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta,
                                                     nullptr, nullptr, epoch, groups);
    }
    return 0;
#endif
}

// Check all sticky channel errors after draining the stream, outside the timed interval.
extern "C" int kda_close()
{
    if (!arena) {
        return -1;
    }
    int errors = 0;
#ifdef FLA_CP_SESSION
    int32_t poison = 0;
    errors |= aclrtMemcpy(&poison, sizeof(poison), kda_error_line(), sizeof(poison),
                          ACL_MEMCPY_DEVICE_TO_HOST);
    if (poison) errors |= 1;
#endif
    for (int group = 0; group < ArenaGroups; ++group) {
        for (int lane = 0; lane < 2; ++lane) {
            int code = 0;
            auto* src = arena + group * GROUP_BYTES + ARENA + lane * LINE_BYTES;
            if constexpr (TEST_SCAN) {
                src = reinterpret_cast<uint8_t*>(reinterpret_cast<ScanGroup*>(arena)[group].error[lane]);
            }
            int rc = aclrtMemcpy(&code, sizeof(code), src, sizeof(code), ACL_MEMCPY_DEVICE_TO_HOST);
            errors |= code | rc;
        }
    }
#ifdef FLA_CP_DYNAMIC
    if (local) errors |= aclrtFree(local);
    local = nullptr;
    localBytes = 0;
    currentScan = 0;
    session = {};
#endif
    aclshmem_free(arena);
    arena = nullptr;
    return aclshmem_finalize() | errors;
}
