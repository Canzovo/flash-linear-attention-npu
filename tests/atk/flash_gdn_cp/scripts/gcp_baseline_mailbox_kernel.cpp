#include <cstdint>
#include <cstring>

#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"
#include "gdn_cp_shmem_exchange.h"
#include "utils.h"

namespace {
using namespace FlashGdnCp;
constexpr uint32_t kCopyBytes = 64 * 1024;

void __aicore__ CopyLocal(GM_ADDR dst, GM_ADDR src, uint64_t bytes)
{
    AscendC::GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer(dst);
    AscendC::GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer(src);
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECIN, 0, kCopyBytes);
    using namespace AscendC;
    for (uint64_t offset = 0; offset < bytes; offset += kCopyBytes) {
        const uint32_t count = bytes - offset < kCopyBytes ? bytes - offset : kCopyBytes;
        DataCopy(ub, srcGm[offset], count);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopy(dstGm[offset], ub, count);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}
}

extern "C" [[bisheng::core_ratio(0,1)]] __global__ __aicore__
void GdnCpBaselineAllGather(GM_ADDR input, GM_ADDR output, GM_ADDR arena,
                            uint32_t rank, uint32_t ranks, uint32_t heads, int32_t generation)
{
    const FlashGdnCp::ShmemWindow layout{ranks, 1, heads};
    const uint64_t bytes = heads * FlashGdnCp::kRecordBytes;
    const uint64_t ready = rank * FlashGdnCp::kSignalStride;
    const uint64_t receive = 2 * ranks * FlashGdnCp::kSignalStride + (rank + 1) * bytes;
    // SHMEM put-with-signal consumes GM, so the prepared summary can be used directly.
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        if (peer != rank) {
            aclshmem_putmem_signal(arena + receive, input, bytes,
                reinterpret_cast<__gm__ int32_t *>(arena + ready),
                generation, ACLSHMEM_SIGNAL_SET, peer);
        }
    }
    FlashGdnCp::ShmemMailbox mailbox(arena, layout, rank);
    for (uint32_t source = 0; source < ranks; ++source) {
        GM_ADDR src = input;
        if (source != rank) {
            do { src = mailbox.TryReceive(source, 0, generation); } while (src == nullptr);
        }
        CopyLocal(output + source * bytes, src, bytes);
        if (source != rank) {
            mailbox.Acknowledge(source, 0, generation);
        }
    }
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        if (peer != rank) {
            while (!mailbox.HasAck(peer, 0, generation)) {}
        }
    }
}

namespace {
struct State {
    uint8_t *arena;
    int32_t generation;
};
}

extern "C" int FlashGdnCpBenchOpen(int rank, int size, const char *endpoint, size_t bytes, void **state)
{
    aclshmemx_init_attr_t attrs{};
    aclshmemx_uniqueid_t uid{};
    if (bytes == 0 || bytes % kRecordBytes != 0) {
        return -1;
    }
    const ShmemWindow layout{static_cast<uint32_t>(size), 1, bytes / kRecordBytes};
    const auto heapBytes = layout.Bytes() + 32 * 1024 * 1024;
    const auto aligned = (heapBytes + ACLSHMEM_PAGE_SIZE - 1) / ACLSHMEM_PAGE_SIZE * ACLSHMEM_PAGE_SIZE;
    test_set_attr(rank, size, aligned, endpoint, uid, &attrs);
    const int init = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs);
    if (init != 0) {
        return init;
    }
    auto arena = static_cast<uint8_t *>(aclshmem_malloc(layout.Bytes()));
    if (arena == nullptr) {
        aclshmem_finalize();
        return -1;
    }
    const int reset = aclrtMemset(arena, layout.Bytes(), 0, layout.Bytes());
    if (reset != 0) {
        aclshmem_free(arena);
        aclshmem_finalize();
        return reset;
    }
    *state = new State{arena, 0};
    aclshmem_barrier_all();
    return 0;
}

extern "C" int FlashGdnCpBenchAllGather(void *state, uint8_t *input, uint8_t *output, size_t bytes,
                                       int rank, int size, aclrtStream stream)
{
    auto &s = *static_cast<State *>(state);
    const uint32_t heads = bytes / kRecordBytes;
    GdnCpBaselineAllGather<<<1, nullptr, stream>>>(input, output, s.arena, rank, size, heads, ++s.generation);
    return aclrtSynchronizeStream(stream);
}

extern "C" int FlashGdnCpBenchClose(void *state)
{
    auto s = static_cast<State *>(state);
    aclshmem_barrier_all();
    aclshmem_free(s->arena);
    delete s;
    return aclshmem_finalize();
}
