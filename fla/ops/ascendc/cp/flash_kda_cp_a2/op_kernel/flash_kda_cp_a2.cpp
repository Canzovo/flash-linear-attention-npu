// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "kernel_operator.h"
#include "flash_kda_cp_a2_tiling.h"
#include "flash_kda_cp_a2_tiling_key.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#include "lib/matmul_intf.h"
#include "shmem/owner64_schedule.h"
#endif

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
using namespace KcpShmem;
namespace {
constexpr uint32_t kMaxHeads = 128;

__aicore__ inline bool DecodeGather(GM_ADDR context, GM_ADDR meta, const FlashKdaCpA2Tiling& td,
                                    GatherForward& p)
{
    const auto* ctx = reinterpret_cast<__gm__ const int64_t*>(context);
    const auto rank = ctx[1];
    const auto address = static_cast<uint64_t>(ctx[2]);
    const auto capacity = ctx[4];
    const auto mode = ctx[0];
    if ((mode != kExchangeRelayV2 && mode != kExchangeRelayProxy) ||
        td.exchangeMode != mode ||
        rank < 0 || rank >= td.ranks || capacity < td.heads || capacity > kMaxHeads ||
        address == 0 || address % kLine != 0) {
        return false;
    }
    const auto window = BuildGatherWindow(td.ranks, capacity, mode);
    if (ctx[3] != window.bytes) {
        return false;
    }
    const auto* peers = ctx + kForwardWindowHeader;
    // The host checked SHMEM PE and group size at window creation.
    // AIC and AIV must make the same decision before cross-core waits.
    if (peers[rank] < 0 || peers[rank] >= td.ranks) return false;
    p.arena = reinterpret_cast<GM_ADDR>(address);
    p.window = window;
    if (td.preNumRanks > rank || td.postNumRanks >= td.ranks - rank) {
        return false;
    }
    const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(meta);
    if (offsets[0] != 0 || offsets[td.segments] != td.tokens) {
        return false;
    }
    uint32_t chunks = 0;
    for (uint32_t segment = 0; segment < td.segments; ++segment) {
        if (offsets[segment + 1] <= offsets[segment] || offsets[segment + 1] % 64 != 0) {
            return false;
        }
        if (td.savedChunks) {
            chunks += (static_cast<uint32_t>(offsets[segment + 1] - offsets[segment]) + 31U) / 32U;
        }
    }
    if (chunks != td.savedChunks) {
        return false;
    }
    for (uint32_t source = 0; source < td.ranks; ++source) {
        if (peers[source] < 0 || peers[source] >= td.ranks) {
            return false;
        }
    }
    p.offsets = meta;
    p.rankToPe = peers;
    p.rank = rank;
    p.firstSource = rank - td.preNumRanks;
    p.postNumRanks = td.postNumRanks;
    p.exchangeMode = td.exchangeMode;
    return true;
}
} // namespace
#endif

template <uint32_t BLOCK_TOKENS, uint32_t TRANSPORT>
__global__ __aicore__ void flash_kda_cp_a2(
    GM_ADDR commContext, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR beta,
    GM_ADDR alpha, GM_ADDR bias, GM_ADDR offsets, GM_ADDR output, GM_ADDR finalState,
    GM_ADDR h0, GM_ADDR aqk, GM_ADDR akk, GM_ADDR gk, GM_ADDR w, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR vNew, GM_ADDR h, GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FlashKdaCpA2Tiling);
    GET_TILING_DATA(td, tiling);
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
    GatherForward gather{};
    gather.q = q;
    gather.k = k;
    gather.v = v;
    gather.gate = gate;
    gather.beta = beta;
    gather.alpha = alpha;
    gather.bias = td.hasBias ? bias : nullptr;
    gather.output = output;
    gather.finalState = finalState;
    gather.ranks = td.ranks;
    gather.tokens = td.tokens;
    gather.segments = td.segments;
    gather.heads = td.heads;
    gather.workers = td.workers;
    gather.controlWorker = td.controlWorker;
    gather.epoch = td.epoch;
    gather.gateFlags = td.gateFlags;
    gather.queryScale = td.queryScale;
    gather.lowerBound = td.lowerBound;
    gather.inputStrides = td.useInputStrides ? td.inputStrides : nullptr;
    gather.saveFinal = td.saveFinal;
    {
        gather.caches = {td.saveTraining ? h0 : nullptr, td.saveTraining ? aqk : nullptr, td.saveTraining ? akk : nullptr, td.disableRecompute ? gk : nullptr, td.disableRecompute ? w : nullptr,
                         td.disableRecompute ? qg : nullptr, td.disableRecompute ? kg : nullptr,
                         td.disableRecompute ? vNew : nullptr, td.savedChunks ? h : nullptr,
                         td.saveTraining && (td.gateFlags & 4U) ? qHat : nullptr,
                         td.saveTraining && (td.gateFlags & 4U) ? kHat : nullptr,
                         td.saveTraining && (td.gateFlags & 4U) ? qRstd : nullptr,
                         td.saveTraining && (td.gateFlags & 4U) ? kRstd : nullptr,
                         td.saveTraining && (td.gateFlags & 16U) ? betaEff : nullptr, td.savedChunks};
    }
    if (DecodeGather(commContext, offsets, td, gather)) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
        GM_ADDR user = AscendC::GetUserWorkspace(workspace);
        if (user == nullptr) {
            user = workspace + td.systemWorkspace;
        }
        if constexpr (BLOCK_TOKENS == 64 && (TRANSPORT == kExchangeRelayV2 || TRANSPORT == kExchangeRelayProxy)) {
            RunOwner64<TRANSPORT == kExchangeRelayProxy>(gather, user);
        }

#endif
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
    } else if (gather.arena != nullptr) {
        if ASCEND_IS_AIV {
            if (AscendC::GetBlockIdx() == 0) {
                Mark(gather.arena + gather.window.completed, kError);
            }
        }
#endif
    }
#endif
}
