/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository.
 */
#ifndef FLASH_GDN_CP_DENSE_KERNEL_H
#define FLASH_GDN_CP_DENSE_KERNEL_H

#include "kernel_operator.h"
#include "flash_gdn_cp_affine.h"
#include "gdn_cp_shmem_exchange.h"
#ifdef FLASH_GDN_CP_STANDALONE
namespace AscendC { namespace MicroAPI = Reg; }
#endif
#include "chunk32/gdn_cp_chunk32.h"
#include "flash_gdn_cp_prefix.h"

namespace FlashGdnCp {
struct DenseLaunch {
    uint32_t valueHeads;
    uint32_t keyHeads;
    uint32_t tokens;
    uint32_t computeGroups;
    uint32_t rank;
    uint32_t ranks;
    int32_t generation;
    float scale;
    uint64_t flagsOffset;
    GM_ADDR rankToPe = nullptr;
    bool balanceHeadOwners = false;
    uint32_t pre = rank;
    uint32_t post = ranks - rank - 1;
    uint32_t tailPre = rank;
};

__aicore__ inline uint64_t ProducerFlag(uint32_t head, uint32_t sub)
{
    return (static_cast<uint64_t>(head) * 2 + sub) * kSignalStride;
}

__aicore__ inline uint64_t H0Flag(uint32_t head, uint32_t heads)
{
    return (2 * static_cast<uint64_t>(heads) + head) * kSignalStride;
}

__aicore__ inline bool HasGeneration(GM_ADDR address, int32_t generation)
{
    auto signal = reinterpret_cast<__gm__ int32_t *>(address);
    return aclshmem_int32_test(signal, ACLSHMEM_CMP_EQ, generation);
}

__aicore__ inline int32_t GetPe(const DenseLaunch &p, uint32_t logicalRank)
{
#ifdef FLASH_GDN_CP_STANDALONE
    return logicalRank;
#else
    if (p.rankToPe == nullptr) {
        return logicalRank;
    }
    return static_cast<int32_t>(Gm<int64_t>(p.rankToPe).GetValue(logicalRank));
#endif
}

__aicore__ inline bool BatchReady(GM_ADDR flags, const DenseLaunch &p, uint32_t begin, uint32_t end,
                                    bool outgoing)
{
    for (uint32_t head = begin; head < end; ++head) {
        if (outgoing) {
            if (!HasGeneration(flags + ProducerFlag(head, 0), p.generation) ||
                !HasGeneration(flags + ProducerFlag(head, 1), p.generation)) {
                return false;
            }
        } else if (!HasGeneration(flags + H0Flag(head, p.valueHeads), p.generation)) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void Progress(GM_ADDR arena, GM_ADDR flags, const ShmemWindow &layout, const DenseLaunch &p)
{
    ShmemMailbox mailbox(arena, layout, p.rank);
    uint32_t sendLeft = p.post != 0 ? layout.depth : 0;
    uint32_t ackLeft = p.pre != 0 ? layout.depth : 0;
    while (sendLeft > 0 || ackLeft > 0) {
        for (uint32_t batch = 0; batch < layout.depth; ++batch) {
            const uint32_t begin = batch * layout.headsPerSlot;
            const uint32_t stop = begin + layout.headsPerSlot;
            const uint32_t end = stop < p.valueHeads ? stop : p.valueHeads;
            // A rank does not send to itself. Its own READY and ACK cells
            // record the progress AIV's two independent operations for this batch.
            GM_ADDR sent = arena + layout.Ready(p.rank, batch);
            GM_ADDR acked = arena + layout.Ack(p.rank, batch);
            if (sendLeft > 0 && !HasGeneration(sent, p.generation) && BatchReady(flags, p, begin, end, true)) {
                for (uint32_t peer = p.rank + 1; peer <= p.rank + p.post; ++peer) {
                    mailbox.TrySend(peer, GetPe(p, peer), batch, end - begin, p.generation, 0);
                }
                WriteGeneration(sent, p.generation);
                --sendLeft;
            }
            if (ackLeft > 0 && !HasGeneration(acked, p.generation) && BatchReady(flags, p, begin, end, false)) {
                for (uint32_t source = p.rank - p.pre; source < p.rank; ++source) {
                    mailbox.Acknowledge(GetPe(p, source), batch, p.generation);
                }
                WriteGeneration(acked, p.generation);
                --ackLeft;
            }
        }
    }
    // Drain the send credits before the next epoch can reuse the same slots.
    for (uint32_t peer = p.rank + 1; peer <= p.rank + p.post; ++peer) {
        for (uint32_t batch = 0; batch < layout.depth; ++batch) {
            while (!mailbox.HasAck(peer, batch, p.generation)) {}
        }
    }
}

struct BatchRange {
    uint32_t begin;
    uint32_t end;
};

// Exclude groups with extra summary or formal heads when the other groups
// can cover all batches. Divide the batch indices among the selected groups.
__aicore__ inline BatchRange OwnedBatches(uint32_t group, uint32_t groups, uint32_t busy, uint32_t batches)
{
    const uint32_t first = groups - busy >= batches ? busy : 0;
    if (group < first) {
        return {0, 0};
    }
    const uint32_t eligible = groups - first;
    const uint64_t pos = group - first;
    return {static_cast<uint32_t>(pos * batches / eligible),
            static_cast<uint32_t>((pos + 1) * batches / eligible)};
}

enum class BatchAction { Send, Ack, Drain };

template <BatchAction action>
__aicore__ inline void ServiceBatches(GM_ADDR arena, GM_ADDR flags, const ShmemWindow &layout,
                                     const DenseLaunch &p, BatchRange owned, uint32_t sub)
{
    if ASCEND_IS_AIV {
        if (sub != 0 || owned.begin == owned.end) {
            return;
        }
        ShmemMailbox mailbox(arena, layout, p.rank);
        for (uint32_t batch = owned.begin; batch < owned.end; ++batch) {
            const uint32_t begin = batch * layout.headsPerSlot;
            const uint32_t limit = begin + layout.headsPerSlot;
            const uint32_t end = limit < p.valueHeads ? limit : p.valueHeads;
            if constexpr (action == BatchAction::Send) {
                if (p.post != 0) {
                    while (!BatchReady(flags, p, begin, end, true)) {}
                    for (uint32_t peer = p.rank + 1; peer <= p.rank + p.post; ++peer) {
                        mailbox.TrySend(peer, GetPe(p, peer), batch, end - begin, p.generation, 0);
                    }
                }
            } else if constexpr (action == BatchAction::Ack) {
                while (!BatchReady(flags, p, begin, end, false)) {}
                for (uint32_t source = p.rank - p.pre; source < p.rank; ++source) {
                    mailbox.Acknowledge(GetPe(p, source), batch, p.generation);
                }
            } else {
                for (uint32_t peer = p.rank + 1; peer <= p.rank + p.post; ++peer) {
                    while (!mailbox.HasAck(peer, batch, p.generation)) {}
                }
            }
        }
    }
}

__aicore__ inline void BuildInitial(GM_ADDR arena, GM_ADDR flags, GM_ADDR initial,
                                   const ShmemWindow &layout, const DenseLaunch &p,
                                   uint32_t head, uint32_t sub)
{
    const uint32_t batch = head / layout.headsPerSlot;
    if ASCEND_IS_AIV {
        ShmemMailbox mailbox(arena, layout, p.rank);
        for (uint32_t source = p.rank - p.pre; source < p.rank; ++source) {
            while (mailbox.TryReceive(source, batch, p.generation) == nullptr) {}
        }
    }
    const uint64_t sourceStride = layout.depth * layout.headsPerSlot * kRecordBytes;
    GM_ADDR summary = arena + layout.Rx(p.rank - p.pre, batch) + head % layout.headsPerSlot * kRecordBytes;
    GM_ADDR state = initial + head * kSquare * sizeof(float);
    if ASCEND_IS_AIV {
        PrefixMoveRows(summary, sourceStride, p.pre, state, sub);
        Fence<HardEvent::MTE3_S>();
    }
    if ASCEND_IS_AIC {
        for (uint32_t source = 1; source < p.pre; ++source) {
            WaitForPrefixRows();
            PrefixProduct(summary + source * sourceStride + kSquare * sizeof(float), state);
        }
        WaitForPrefixRows();
        Fence<HardEvent::MTE2_S>();
        WriteGeneration(flags + H0Flag(head, p.valueHeads), p.generation);
    }
}

#include "flash_gdn_cp_scan.h"

template <bool kScan = false, bool kPacked = false, bool kShareBatch = false>
__aicore__ inline void RunDense(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR arena,
                                GM_ADDR initial, GM_ADDR o, GM_ADDR finalScratch, const DenseLaunch &p,
                                GM_ADDR localCu = nullptr, uint32_t segments = 0)
{
    uint32_t group = AscendC::GetBlockIdx();
    uint32_t sub = 0;
    if ASCEND_IS_AIV {
        group /= AscendC::GetSubBlockNum();
        sub = AscendC::GetSubBlockIdx();
    }
    const auto layout = DenseHeadWindow(p.ranks, p.valueHeads);
    const auto scan = ScanHeadWindow(p.ranks, p.valueHeads);
    GM_ADDR flags = arena + p.flagsOffset;
    if (!kShareBatch && group == p.computeGroups) {
        if ASCEND_IS_AIV {
            if (sub == 0) {
                if constexpr (kScan) {
                    ScanProgress(arena, flags, scan, p);
                } else {
                    Progress(arena, flags, layout, p);
                }
            }
        }
        return;
    }
    if (group >= p.computeGroups) {
        return;
    }

    // Summary owners with an extra head occupy [0, excess). Rotate formal
    // owners to minimize overlap, keeping their union in [0, excess + swap).
    const uint32_t excess = p.valueHeads % p.computeGroups;
    const uint32_t spare = p.computeGroups - excess;
    const uint32_t swap = p.balanceHeadOwners && p.post != 0 ? (excess < spare ? excess : spare) : 0;
    const uint32_t firstHead = (group + p.computeGroups - swap) % p.computeGroups;
    const BatchRange owned = kShareBatch ?
        OwnedBatches(group, p.computeGroups, excess + swap, layout.depth) : BatchRange{0, 0};

    // Every group publishes its first head before any sender waits. Only
    // complete batches within that first wave can be sent at this point.
    const uint32_t firstWaveBatches = p.valueHeads > p.computeGroups ? p.computeGroups / layout.headsPerSlot : 0;
    const uint32_t sendSplit = firstWaveBatches <= owned.begin ? owned.begin :
        (firstWaveBatches < owned.end ? firstWaveBatches : owned.end);

    Chunk32Layout tiling{};
    tiling.B = 1;
    tiling.HV = p.valueHeads;
    tiling.HK = p.keyHeads;
    tiling.T = p.tokens;
    tiling.initialFp32 = 1;
    tiling.finalFp32 = 1;
    tiling.scale = p.scale;
    tiling.coreNum = p.computeGroups;

    const auto cu = reinterpret_cast<__gm__ const int32_t *>(localCu);
    // A tail starting on this rank has zero incoming state. Its final state
    // is the first E used by every successor, even if our first segment continued.
    const bool seedTail = kPacked ? (p.post != 0 && p.tailPre == 0) : p.rank == 0;
    if constexpr (!kScan) {
        if (seedTail) {
            // The first shard starts at zero. Its FP32 final H is E_0,
            // and prefix composition starts at E_0 without consuming M_0.
            Chunk32::Kernel<true, kPacked> seed;
            seed.Init(q, k, v, g, beta, nullptr, nullptr, o, arena + layout.Tx(0),
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
            if constexpr (kPacked) {
                seed.BindPackedRange(cu[segments - 1], p.tokens);
            }
            seed.SetFinalStateStride(2 * kSquare);
            for (uint32_t head = group; head < p.valueHeads; head += p.computeGroups) {
                seed.BindDenseHead(head);
                seed.Process();
                if ASCEND_IS_AIV {
                    AscendC::TPipe pipe;
                    Fence<HardEvent::MTE3_S>();
                    WriteGeneration(flags + ProducerFlag(head, sub), p.generation);
                }
                if constexpr (kShareBatch) {
                    if (head == group && owned.begin < sendSplit) {
                        ServiceBatches<BatchAction::Send>(arena, flags, layout, p, {owned.begin, sendSplit}, sub);
                    }
                }
            }
            if constexpr (!kPacked && !kShareBatch) {
                return;
            }
        }
    }

    if (p.post != 0 && (kScan || !seedTail)) {
        Chunk32::Kernel<true, kPacked> summary;
        summary.Init(q, k, v, g, beta, nullptr, nullptr, nullptr, arena + (kScan ? scan.Tx(0, 0) : layout.Tx(0)),
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
        if constexpr (kPacked) {
            summary.BindPackedRange(cu[segments - 1], p.tokens);
        }
        // Finish this worker's summaries without waiting for incoming H0.
        // Every completed head can contribute to a READY batch immediately.
        for (uint32_t head = group; head < p.valueHeads; head += p.computeGroups) {
            summary.BindDenseHead(head);
            summary.ProcessAffine();
            if ASCEND_IS_AIV {
                WriteGeneration(flags + ProducerFlag(head, sub), p.generation);
            }
            if constexpr (kShareBatch) {
                if (head == group && owned.begin < sendSplit) {
                    ServiceBatches<BatchAction::Send>(arena, flags, layout, p, {owned.begin, sendSplit}, sub);
                }
            }
        }
    }

    if constexpr (kShareBatch) {
        ServiceBatches<BatchAction::Send>(arena, flags, layout, p, {sendSplit, owned.end}, sub);
        if (!kPacked && seedTail) {
            ServiceBatches<BatchAction::Drain>(arena, flags, layout, p, owned, sub);
            return;
        }
    }
    if constexpr (kScan) {
        for (uint32_t head = group; head < p.valueHeads; head += p.computeGroups) {
            ForwardScanSummary(arena, flags, scan, p, head, sub);
        }
    }
    tiling.hasInitial = p.pre != 0;
    Chunk32::Kernel<true, kPacked> op;
    op.Init(q, k, v, g, beta, initial, nullptr, o, finalScratch, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
    if constexpr (kPacked) {
        // A fresh state for each locally starting sequence. Keep the original
        // packed offsets and finish these outputs before waiting on the prefix.
        const uint32_t stop = segments - ((!kScan && seedTail) ? 1 : 0);
        if ((p.pre != 0 ? 1U : 0U) < stop) {
            auto localTiling = tiling;
            localTiling.hasInitial = 0;
            Chunk32::Kernel<true, true> local;
            local.Init(q, k, v, g, beta, nullptr, nullptr, o, finalScratch, nullptr, nullptr,
                       nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, localTiling);
            for (uint32_t seg = p.pre != 0 ? 1 : 0; seg < stop; ++seg) {
                local.BindPackedRange(cu[seg], cu[seg + 1]);
                for (uint32_t head = firstHead; head < p.valueHeads; head += p.computeGroups) {
                    local.BindDenseHead(head);
                    local.Process();
                    if ASCEND_IS_AIV {
                        AscendC::TPipe pipe;
                        Fence<HardEvent::MTE3_S>();
                    }
                }
            }
        }
        if (p.pre == 0) {
            if constexpr (kShareBatch) {
                ServiceBatches<BatchAction::Drain>(arena, flags, layout, p, owned, sub);
            }
            return;
        }
        op.BindPackedRange(0, cu[1]);
    }
    for (uint32_t head = firstHead; head < p.valueHeads; head += p.computeGroups) {
        if (p.pre != 0) {
            AscendC::TPipe pipe;
            if constexpr (kScan) {
                BuildScanInitial(arena, flags, initial, scan, p, head, sub);
            } else {
                BuildInitial(arena, flags, initial, layout, p, head, sub);
            }
        }
        if constexpr (kShareBatch) {
            // An owner can have several formal heads. Publish its final H0
            // before waiting for other groups, so batch ACKs cannot form a cycle.
            if (p.pre != 0 && p.valueHeads - head <= p.computeGroups) {
                ServiceBatches<BatchAction::Ack>(arena, flags, layout, p, owned, sub);
            }
        }
        op.BindDenseHead(head);
        op.Process();
        if ASCEND_IS_AIV {
            // End the previous head's output and scratch stores before reusing UB.
            AscendC::TPipe pipe;
            Fence<HardEvent::MTE3_S>();
        }
    }
    if constexpr (kShareBatch) {
        ServiceBatches<BatchAction::Drain>(arena, flags, layout, p, owned, sub);
    }
}
}
#endif
