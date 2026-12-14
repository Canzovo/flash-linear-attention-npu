// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "forward_exchange.h"

namespace KcpShmem {
// In trimmed gather, composing a prefix writes one 128x128 FP32 product.
// Use the unused upper half of worker 0's 256 KiB affine scratch for flags.
// The host already clears this region when the symmetric window is created.
constexpr uint32_t kBatchHeads = 4;
constexpr uint32_t kBatchMaxHeads = 128;
constexpr uint32_t kBatchLine = 64;
constexpr uint32_t kBatchOffset = kPrefixWorker / 2;
constexpr uint32_t kStopHead = 255;
static_assert(kState <= kBatchOffset);

struct BatchMailbox {
    GM_ADDR base;
    uint32_t heads, batches, workers, ranks;

    __aicore__ explicit BatchMailbox(const GatherForward& p, uint32_t headsPerBatch = kBatchHeads)
        : base(p.arena + p.window.scratch + kBatchOffset), heads(p.heads),
          batches((p.heads + headsPerBatch - 1) / headsPerBatch), workers(p.workers), ranks(p.ranks) {}

    __aicore__ bool Fits() const {
        return (uint64_t{ranks} * batches + 2 * heads + 2 * workers) * kBatchLine <= kPrefixWorker - kBatchOffset;
    }
    __aicore__ GM_ADDR Ready(uint32_t source, uint32_t batch) const {
        return base + (uint64_t{source} * batches + batch) * kBatchLine;
    }
    __aicore__ GM_ADDR Produced(uint32_t head, uint32_t lane) const {
        return Ready(ranks, 0) + (2 * head + lane) * kBatchLine;
    }
    __aicore__ GM_ADDR Request(uint32_t worker) const {
        return Produced(heads, 0) + worker * kBatchLine;
    }
    __aicore__ GM_ADDR PacketStaging(uint32_t worker) const {
        // Request(0) is the epoch grant, followed by one completion line per packet.
        const uint32_t reserved = workers > batches ? workers : batches + 1;
        return Request(reserved + worker);
    }
    __aicore__ GM_ADDR Reply(uint32_t worker) const {
        return Request(workers + worker);
    }
};

// A line has a single writer. Read epoch and payload together (one aligned
// load); invalidate the local cache before checking MTE3 / remote writes.
__aicore__ inline uint64_t BatchRead(GM_ADDR addr)
{
    GlobalTensor<uint64_t> field;
    field.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(addr));
    DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(field);
    return field.GetValue(0);
}

} // namespace KcpShmem
