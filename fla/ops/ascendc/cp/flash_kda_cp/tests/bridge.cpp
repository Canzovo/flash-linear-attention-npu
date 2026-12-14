// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Benchmark adapter. One session per process. The caller owns tensors and stream.
#include <cstring>
#include "acl/acl.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"
#include "../op_kernel/c3.h"

using namespace FlashKdaCp;
namespace {
uint8_t* arena = nullptr;
uint64_t ffts = 0;
int nextEpoch = 0;
constexpr size_t HEAP_BYTES = (TEST_SCAN ? 192ULL : 64ULL) << 20;
constexpr size_t BYTES_PER_GROUP = TEST_SCAN ? sizeof(ScanGroup) +
    (TEST_SCAN == 2 ? sizeof(TreeScratch) : 0) : GROUP_BYTES;
static_assert(TEST_GROUPS > 0 && TEST_GROUPS <= MAX_GROUPS);
constexpr int HELPERS = TEST_PREP_HELPERS;
static_assert(HELPERS == 0 || (HELPERS == 4 && TEST_SCAN == 1 && TEST_GROUPS == HELPERS * FANOUT));
constexpr size_t ALLOCATION = TEST_GROUPS * BYTES_PER_GROUP + HELPERS * sizeof(PrepHelper);
static_assert(ALLOCATION < HEAP_BYTES && TEST_GROUPS + HELPERS <= MAX_GROUPS);
}

extern "C" int kda_init(int rank, int world, const char* endpoint)
{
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
    attr.local_mem_size = HEAP_BYTES;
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
        auto* groups = reinterpret_cast<ScanGroup*>(arena);
        for (int i = 0; i < TEST_GROUPS; ++i) {
            rc = aclrtMemcpy(groups[i].identity, sizeof(eye), eye, sizeof(eye), ACL_MEMCPY_HOST_TO_DEVICE);
            if (rc) {
                aclshmem_free(arena);
                arena = nullptr;
                aclshmem_finalize();
                return rc;
            }
        }
    }
    ffts = util_get_ffts_config();
    nextEpoch = 1;
    return 0;
}

extern "C" int kda_forward(aclrtStream stream, int heads, uint32_t gate, uint32_t scan,
                           uint8_t* q, uint8_t* k,
                           uint8_t* v, uint8_t* g, uint8_t* beta, uint8_t* aLog, uint8_t* out, uint8_t* meta)
{
    if (!arena || !stream || !q || !k || !v || !g || !beta || !aLog || !out || !meta ||
        heads <= 0 || heads > 128 || nextEpoch > 0xffffff || gate > 2 ||
        scan > 3 || GET_TPL_TILING_KEY(gate, scan, HELPERS) !=
                        GET_TPL_TILING_KEY(TEST_GATE, TEST_SCAN, HELPERS)) {
        return -1;
    }
    const int groups = heads < TEST_GROUPS ? heads : TEST_GROUPS;
    const int epoch = nextEpoch++;
    if constexpr (TEST_SCAN) {
        KdaCpScan<TEST_GATE, TEST_SCAN == 2 ? TEST_GROUPS : 0, TEST_SCAN == 3, HELPERS>
            <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
    } else {
        KdaC0<TEST_GATE><<<groups, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta,
                                                     nullptr, nullptr, epoch, groups);
    }
    return 0;
}

// Check all sticky channel errors after draining the stream, outside the timed interval.
extern "C" int kda_close()
{
    if (!arena) {
        return -1;
    }
    int errors = 0;
    for (int group = 0; group < TEST_GROUPS; ++group) {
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
    aclshmem_free(arena);
    arena = nullptr;
    return aclshmem_finalize() | errors;
}
