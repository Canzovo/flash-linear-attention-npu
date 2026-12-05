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
#include "chunk_gated_delta_rule_fwd_32.h"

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
};

__aicore__ inline uint64_t ProducerFlag(uint32_t head, uint32_t sub)
{
    return (static_cast<uint64_t>(head) * 2 + sub) * kSignalStride;
}

__aicore__ inline uint64_t H0Flag(uint32_t head, uint32_t heads)
{
    return (2 * static_cast<uint64_t>(heads) + head) * kSignalStride;
}

__aicore__ inline void WaitForLocalProducer(GM_ADDR address, int32_t generation)
{
    auto signal = reinterpret_cast<__gm__ int32_t *>(address);
    while (!aclshmem_int32_test(signal, ACLSHMEM_CMP_EQ, generation)) {}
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

__aicore__ inline void Progress(GM_ADDR arena, GM_ADDR flags, const ShmemWindow &layout, const DenseLaunch &p)
{
    ShmemMailbox mailbox(arena, layout, p.rank);
    if (p.rank + 1 < p.ranks) {
        for (uint32_t h = 0; h < p.valueHeads; ++h) {
            WaitForLocalProducer(flags + ProducerFlag(h, 0), p.generation);
            WaitForLocalProducer(flags + ProducerFlag(h, 1), p.generation);
        }
        for (uint32_t peer = p.rank + 1; peer < p.ranks; ++peer) {
            mailbox.TrySend(peer, GetPe(p, peer), 0, p.valueHeads, p.generation, 0);
        }
    }
    if (p.rank != 0) {
        for (uint32_t h = 0; h < p.valueHeads; ++h) {
            WaitForLocalProducer(flags + H0Flag(h, p.valueHeads), p.generation);
        }
        for (uint32_t source = 0; source < p.rank; ++source) {
            mailbox.Acknowledge(GetPe(p, source), 0, p.generation);
        }
    }
    // Flush every credit before another invocation can reuse the window.
    for (uint32_t peer = p.rank + 1; peer < p.ranks; ++peer) {
        while (!mailbox.HasAck(peer, 0, p.generation)) {}
    }
}

__aicore__ inline void BuildInitial(GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
                                   GM_ADDR arena, GM_ADDR flags, GM_ADDR initial,
                                   const ShmemWindow &layout, const DenseLaunch &p,
                                   uint32_t group, uint32_t sub)
{
    if (p.rank + 1 < p.ranks) {
        AffineSummary summary;
        for (uint32_t h = group; h < p.valueHeads; h += p.computeGroups) {
            const uint64_t vToken = static_cast<uint64_t>(h) * p.tokens;
            const uint64_t kToken = static_cast<uint64_t>(h / (p.valueHeads / p.keyHeads)) * p.tokens;
            const uint64_t part = h * kRecordBytes + sub * (kRecordBytes / 2);
            summary.Run(k + kToken * kDim * sizeof(bfloat16_t), v + vToken * kDim * sizeof(bfloat16_t),
                        g + vToken * sizeof(float), beta + vToken * sizeof(bfloat16_t),
                        arena + layout.Tx(0) + part, p.tokens, sub == 1);
            WriteGeneration(flags + ProducerFlag(h, sub), p.generation);
        }
    }
    if (p.rank == 0) {
        return;
    }
    if (sub == 0) {
        ShmemMailbox mailbox(arena, layout, p.rank);
        for (uint32_t source = 0; source < p.rank; ++source) {
            while (mailbox.TryReceive(source, 0, p.generation) == nullptr) {}
        }
        for (uint32_t h = group; h < p.valueHeads; h += p.computeGroups) {
            AffinePrefix(arena + layout.Rx(0, 0) + h * kRecordBytes, p.valueHeads * kRecordBytes, p.rank,
                         initial + h * kSquare * sizeof(float));
            WriteGeneration(flags + H0Flag(h, p.valueHeads), p.generation);
        }
    } else {
        for (uint32_t h = group; h < p.valueHeads; h += p.computeGroups) {
            WaitForLocalProducer(flags + H0Flag(h, p.valueHeads), p.generation);
        }
    }
}

__aicore__ inline void RunDense(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR arena,
                                GM_ADDR initial, GM_ADDR o, GM_ADDR finalScratch, const DenseLaunch &p)
{
    uint32_t group = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        group /= AscendC::GetSubBlockNum();
        const auto sub = AscendC::GetSubBlockIdx();
        AscendC::TPipe pipe;
        const ShmemWindow layout{p.ranks, 1, p.valueHeads};
        GM_ADDR flags = arena + p.flagsOffset;
        if (group == p.computeGroups) {
            if (sub == 0) {
                Progress(arena, flags, layout, p);
            }
            return;
        }
        BuildInitial(k, v, g, beta, arena, flags, initial, layout, p, group, sub);
    }
    if (group >= p.computeGroups) {
        return;
    }

    ChunkGatedDeltaRuleFwd32TilingData tiling{};
    tiling.B = 1;
    tiling.HV = p.valueHeads;
    tiling.HK = p.keyHeads;
    tiling.T = p.tokens;
    tiling.hasInitial = p.rank != 0;
    tiling.initialFp32 = 1;
    tiling.finalFp32 = 1;
    tiling.scale = p.scale;
    tiling.coreNum = p.computeGroups;

    GdnFwd32::Kernel<true> op;
    op.Init(q, k, v, g, beta, initial, nullptr, o, finalScratch, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, tiling);
    op.Process();
}
}
#endif
