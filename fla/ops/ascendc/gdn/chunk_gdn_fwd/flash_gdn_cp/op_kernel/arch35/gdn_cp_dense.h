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
    uint32_t sendLeft = p.rank + 1 < p.ranks ? layout.depth : 0;
    uint32_t ackLeft = p.rank > 0 ? layout.depth : 0;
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
                for (uint32_t peer = p.rank + 1; peer < p.ranks; ++peer) {
                    mailbox.TrySend(peer, GetPe(p, peer), batch, end - begin, p.generation, 0);
                }
                WriteGeneration(sent, p.generation);
                --sendLeft;
            }
            if (ackLeft > 0 && !HasGeneration(acked, p.generation) && BatchReady(flags, p, begin, end, false)) {
                for (uint32_t source = 0; source < p.rank; ++source) {
                    mailbox.Acknowledge(GetPe(p, source), batch, p.generation);
                }
                WriteGeneration(acked, p.generation);
                --ackLeft;
            }
        }
    }
    // Drain the send credits before the next epoch can reuse the same slots.
    for (uint32_t peer = p.rank + 1; peer < p.ranks; ++peer) {
        for (uint32_t batch = 0; batch < layout.depth; ++batch) {
            while (!mailbox.HasAck(peer, batch, p.generation)) {}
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
        for (uint32_t source = 0; source < p.rank; ++source) {
            while (mailbox.TryReceive(source, batch, p.generation) == nullptr) {}
        }
    }
    const uint64_t sourceStride = layout.depth * layout.headsPerSlot * kRecordBytes;
    GM_ADDR summary = arena + layout.Rx(0, batch) + head % layout.headsPerSlot * kRecordBytes;
    GM_ADDR state = initial + head * kSquare * sizeof(float);
    if ASCEND_IS_AIV {
        PrefixMoveRows(summary, sourceStride, p.rank, state, sub);
        Fence<HardEvent::MTE3_S>();
    }
    if ASCEND_IS_AIC {
        for (uint32_t source = 1; source < p.rank; ++source) {
            WaitForPrefixRows();
            PrefixProduct(summary + source * sourceStride + kSquare * sizeof(float), state);
        }
        WaitForPrefixRows();
        Fence<HardEvent::MTE2_S>();
        WriteGeneration(flags + H0Flag(head, p.valueHeads), p.generation);
    }
}

#include "flash_gdn_cp_scan.h"

template <bool kScan = false>
__aicore__ inline void RunDense(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR arena,
                                GM_ADDR initial, GM_ADDR o, GM_ADDR finalScratch, const DenseLaunch &p)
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
    if (group == p.computeGroups) {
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

    Chunk32Layout tiling{};
    tiling.B = 1;
    tiling.HV = p.valueHeads;
    tiling.HK = p.keyHeads;
    tiling.T = p.tokens;
    tiling.initialFp32 = 1;
    tiling.finalFp32 = 1;
    tiling.scale = p.scale;
    tiling.coreNum = p.computeGroups;

    if constexpr (!kScan) {
        if (p.rank == 0) {
            // The first shard starts at zero. Its FP32 final H is E_0,
            // and prefix composition starts at E_0 without consuming M_0.
            Chunk32::Kernel<true> seed;
            seed.Init(q, k, v, g, beta, nullptr, nullptr, o, arena + layout.Tx(0),
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
            seed.SetFinalStateStride(2 * kSquare);
            for (uint32_t head = group; head < p.valueHeads; head += p.computeGroups) {
                seed.BindDenseHead(head);
                seed.Process();
                if ASCEND_IS_AIV {
                    AscendC::TPipe pipe;
                    Fence<HardEvent::MTE3_S>();
                    WriteGeneration(flags + ProducerFlag(head, sub), p.generation);
                }
            }
            return;
        }
    }

    if (p.rank + 1 < p.ranks) {
        Chunk32::Kernel<true> summary;
        summary.Init(q, k, v, g, beta, nullptr, nullptr, nullptr, arena + (kScan ? scan.Tx(0, 0) : layout.Tx(0)),
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
        // Finish this worker's summaries without waiting for incoming H0.
        // Every completed head can contribute to a READY batch immediately.
        for (uint32_t head = group; head < p.valueHeads; head += p.computeGroups) {
            summary.BindDenseHead(head);
            summary.ProcessAffine();
            if ASCEND_IS_AIV {
                WriteGeneration(flags + ProducerFlag(head, sub), p.generation);
            }
        }
    }

    if constexpr (kScan) {
        for (uint32_t head = group; head < p.valueHeads; head += p.computeGroups) {
            ForwardScanSummary(arena, flags, scan, p, head, sub);
        }
    }
    tiling.hasInitial = p.rank != 0;
    Chunk32::Kernel<true> op;
    op.Init(q, k, v, g, beta, initial, nullptr, o, finalScratch, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
    // Offset the extra formal heads when there are enough single-head
    // groups. The logical head ID still indexes each payload and output.
    const uint32_t excess = p.valueHeads % p.computeGroups;
    const uint32_t swap = p.balanceHeadOwners && p.rank + 1 < p.ranks &&
        p.valueHeads / p.computeGroups == 1 && excess <= p.computeGroups / 2 ? excess : 0;
    const uint32_t firstHead = (group + p.computeGroups - swap) % p.computeGroups;
    for (uint32_t head = firstHead; head < p.valueHeads; head += p.computeGroups) {
        if (p.rank > 0) {
            AscendC::TPipe pipe;
            if constexpr (kScan) {
                BuildScanInitial(arena, flags, initial, scan, p, head, sub);
            } else {
                BuildInitial(arena, flags, initial, layout, p, head, sub);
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
}
}
#endif
