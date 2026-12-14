// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "flash_kda_cp.h"

namespace FlashKdaCp {
// A distance has its own pair of [B, A] channels per worker and per AIV.
// SHMEM slots are disjoint across levels even for skewed producer progress.
constexpr int LEVELS = 7;
constexpr int CACHE_TILES = 64;
struct Links {
    int left[LEVELS];
    int right[LEVELS];
};

struct Summary {
    float b[K * K];
    float a[K * K];
};

struct ScanGroup {
    TileCache<CACHE_TILES> cache;
    Summary right, left;
    float w[TILE], kg[TILE];
    uint8_t slots[LEVELS][2][2][LANE_BYTES];
    uint8_t shift[2][LANE_BYTES];
    int32_t error[2][LINE_BYTES / sizeof(int32_t)];
    float zeros[K * K];
    float identity[K * K];
};
static_assert(sizeof(ScanGroup) * MAX_GROUPS < (188ULL << 20));
static_assert(sizeof(ScanGroup) % LINE_BYTES == 0);

// Two independent FP32 L1 banks, each up to 128 x 128. The right
// operand uses the 3D conversion into L0B for the 16x8 FP32 fractal.
template<int Rows, int Depth, bool Transpose = false>
__aicore__ inline void MatFp32(TPipe& pipe, GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out)
{
    SetHF32Mode(HF32Mode::DISABLE);
    LocalTensor<float> a1(TPosition::A1, 0, K * K);
    LocalTensor<float> b1(TPosition::A1, STATE_BYTES, K * K);
    LocalTensor<float> a2(TPosition::A2, 0, K * K);
    LocalTensor<float> b2(TPosition::B2, 0, K * K);
    Nd2NzParams cp{};
    cp.ndNum = cp.dstNzNStride = 1;
    cp.nValue = cp.dstNzC0Stride = Transpose ? Depth : Rows;
    cp.dValue = cp.srcDValue = Transpose ? Rows : Depth;
    DataCopy(a1, Gm<float>(lhs), cp);
    cp.nValue = cp.dstNzC0Stride = Depth;
    cp.dValue = cp.srcDValue = K;
    DataCopy(b1, Gm<float>(rhs), cp);
    Fence<HardEvent::MTE2_MTE1>(pipe);
    LoadData3DParamsV2<float> trans{};
    trans.l1H = 1;
    trans.strideW = trans.strideH = trans.filterW = trans.filterH = 1;
    trans.dilationFilterW = trans.dilationFilterH = 1;
    trans.enTranspose = true;
    trans.l1W = trans.mExtension = Depth;
    if constexpr (Transpose) {
        trans.channelSize = trans.kExtension = Rows;
        LoadData(a2, a1, trans);
    } else {
        LoadData2DParams ld{};
        ld.repeatTimes = Depth / 8;
        ld.srcStride = Rows / 16;
        for (int row = 0; row < Rows; row += 16) {
            LoadData(a2[row * Depth], a1[row * 8], ld);
        }
    }
    trans.channelSize = trans.kExtension = K;
    LoadData(b2, b1, trans);
    Fence<HardEvent::MTE1_MTE2>(pipe);
    Fence<HardEvent::MTE1_M>(pipe);
    MmadParams mm{};
    mm.m = Rows;
    mm.k = Depth;
    mm.n = K;
    mm.cmatrixInitVal = true;
    Mmad(LocalTensor<float>(TPosition::CO1, 0, K * K), a2, b2, mm);
    Fence<HardEvent::M_MTE1>(pipe);
    Store<float, Rows>(pipe, out, Rows);
    Fence<HardEvent::FIX_MTE2>(pipe);
}

__aicore__ inline void AdvanceA(__gm__ ScanGroup& group, int tile, int valid, bool first)
{
    auto& cache = group.cache;
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // The first WA is W since the segment starts with A = I.
        if (!first) {
            MatFp32<BT, K>(pipe, Bytes(group.w), Bytes(group.right.a), Bytes(cache.product));
        }
        MatFp32<K, BT, true>(pipe, Bytes(group.kg), first ? Bytes(group.w) : Bytes(cache.product),
                             Bytes(cache.delta));
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        const int off = tile * TILE + tok;
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 0, TILE);
        LocalTensor<float> fp(TPosition::VECCALC, 16384, TILE);
        LocalTensor<float> state(TPosition::VECCALC, 49152, HALF_H);
        LocalTensor<float> delta(TPosition::VECCALC, 81920, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 114688, K / 2);
        DataCopy(tmp, Gm<bfloat16_t>(Bytes(cache.w))[off], HALF_X);
        DataCopy(tmp[HALF_X], Gm<bfloat16_t>(Bytes(cache.kg))[off], HALF_X);
        Fence<HardEvent::MTE2_V>(pipe);
        Cast(fp, tmp, RoundMode::CAST_NONE, TILE);
        const int begin = lane * (BT / 2);
        if (valid < begin + BT / 2) {
            const int count = valid > begin ? (valid - begin) * K : 0;
            PipeBarrier<PIPE_V>();
            Duplicate(fp[count], 0.0f, HALF_X - count);
            Duplicate(fp[HALF_X + count], 0.0f, HALF_X - count);
        }
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.w))[tok], fp, HALF_X);
        DataCopy(Gm<float>(Bytes(group.kg))[tok], fp[HALF_X], HALF_X);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(state, Gm<float>(first ? Bytes(group.identity) : Bytes(group.right.a))[row], HALF_H);
        DataCopy(decay, Gm<float>(Bytes(cache.gk))[tile * TILE + (valid - 1) * K + lane * K / 2], K / 2);
        Fence<HardEvent::MTE2_V>(pipe);
        Exp(decay, decay, K / 2);
        Fence<HardEvent::V_S>(pipe);
        for (int i = 0; i < K / 2; ++i) {
            Muls(state[i * K], state[i * K], decay.GetValue(i), K);
        }
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        DataCopy(delta, Gm<float>(Bytes(cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        PipeBarrier<PIPE_V>();
        Sub(state, state, delta, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.right.a))[row], state, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}

// Send before waiting, including the final exclusive shift. Copy the incoming
// half out of its symmetric slot before releasing the producer. No receiver
// waits for its own outgoing acknowledgement while still owing one upstream.
__aicore__ inline void Exchange(GM_ADDR slot, GM_ADDR src, GM_ADDR dst, int left, int right,
                                int ticket, __gm__ int32_t* error)
{
    StateChannel link(slot, STATE_BYTES / 2);
    if (right >= 0) {
        link.Send(src, STATE_BYTES / 2, right, ticket);
    }
    if (left >= 0) {
        if (link.Wait(link.ready, ticket)) {
            CopyHalf(dst, link.data);
            link.Release(left, ticket);
        } else {
            aclshmemx_signal_op(error, 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
        }
    }
    if (right >= 0 && !link.Wait(link.ack, ticket)) {
        aclshmemx_signal_op(error, 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    }
}

__aicore__ inline void Compose(__gm__ ScanGroup& group)
{
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // R after L. Consume A_R twice before overwriting it.
        MatFp32<K, K>(pipe, Bytes(group.right.a), Bytes(group.left.b), Bytes(group.cache.delta));
        MatFp32<K, K>(pipe, Bytes(group.right.a), Bytes(group.left.a), Bytes(group.right.a));
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int row = GetSubBlockIdx() * HALF_H;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> product(TPosition::VECCALC, 32768, HALF_H);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(b, Gm<float>(Bytes(group.right.b))[row], HALF_H);
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        DataCopy(product, Gm<float>(Bytes(group.cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        Add(b, b, product, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.right.b))[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}

__aicore__ inline void Prefix(__gm__ ScanGroup& group, const __gm__ Links& links, Segment seg, int ticket)
{
    // The final segment only receives its exclusive prefix. It never needs to
    // build its own summary. The other segments form a scan of length N-1.
    for (int d = 0; d < LEVELS; ++d) {
        int left = links.left[d], right = links.right[d];
        if (left < 0 && right < 0) {
            continue;
        }
        if ASCEND_IS_AIV {
            const int lane = GetSubBlockIdx();
            int offset = lane * STATE_BYTES / 2;
            auto* error = group.error[lane];
            Exchange(group.slots[d][lane][0], Bytes(group.right.b) + offset, Bytes(group.left.b) + offset,
                     left, right, ticket, error);
            Exchange(group.slots[d][lane][1], Bytes(group.right.a) + offset, Bytes(group.left.a) + offset,
                     left, right, ticket, error);
        }
        if (left >= 0) {
            Compose(group);
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        // Keep the outgoing B live until the receiving PE has acknowledged it.
        Exchange(group.shift[lane], Bytes(group.right.b) + offset, Bytes(group.left.b) + offset,
                 seg.from, seg.to, ticket, group.error[lane]);
        if (seg.from < 0) {
            CopyHalf(Bytes(group.left.b) + offset, Bytes(group.zeros) + offset);
        }
    }
}

template<uint32_t Gate>
__global__ __mix__(1, 2) void KdaC3(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k,
                                   GM_ADDR v, GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output,
                                   GM_ADDR meta, int epoch, int groups)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    auto& group = reinterpret_cast<__gm__ ScanGroup*>(arena)[worker];
    auto& cache = group.cache;
    const int n = view.tokens, heads = view.heads;
    for (int h = worker; h < heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        for (int i = 0; i < view.segments; ++i) {
            const auto& desc = view.parts[i];
            Segment seg{desc.start, desc.stop, desc.from, desc.to, desc.part};
            const int len = seg.stop - seg.start;
            // An ordered contiguous segment sends one summary at most. Endpoints
            // with no successor can skip both A and B construction altogether.
            if ASCEND_IS_AIV {
                if (seg.to >= 0) {
                    const int off = GetSubBlockIdx() * STATE_BYTES / 2;
                    CopyHalf(Bytes(group.right.b) + off, Bytes(group.zeros) + off);
                }
            }
            // On long segments using summaries, recompute only
            // Prepare (not the state or output) when the full cache does not fit.
            for (int pass = seg.to >= 0 ? 0 : 1; pass <= 1; ++pass) {
                for (int start = 0; start < len; start += CACHE_TILES * BT) {
                    const int span = len - start < CACHE_TILES * BT ? len - start : CACHE_TILES * BT;
                    const int count = (span + BT - 1) / BT;
                    // Prepare does not read H. The last PE works on its own
                    // first batch before waiting for its exclusive prefix.
                    if (pass == 0 || seg.to < 0 || len > CACHE_TILES * BT) {
                        KdaPrepare::PrepareKernelArgs a{};
                        Bind(a, cache, span);
                        a.tiling.gateMode = Gate;
                        a.tiling.totalChunks = count;
                        // For an even number of full chunks, reinterpret the
                        // two halves of this one head as independent work for
                        // the two AIVs. Both still use the same physical A_log.
                        if (span % (2 * BT) == 0) {
                            a.tiling.seqLen = span / 2;
                            a.tiling.totalChunks = count / 2;
                            a.tiling.qkHeadNum = a.tiling.valueHeadNum = 2;
                            a.tiling.headsPerPartition = 2;
                        }
                        const int pos = h * n + seg.start + start;
                        a.q = q + pos * K * 2;
                        a.k = k + pos * K * 2;
                        a.v = v + pos * K * 2;
                        a.rawGate = gate + pos * K * 2;
                        a.beta = beta + pos * 2;
                        a.aLog = aLog + h * 4;
                        Prepare<Gate, true>(a);
                    }
                    if (pass == 1 && start == 0) {
                        Prefix(group, links[i], seg, ticket);
                    }
                    for (int tile = 0; tile < count; ++tile) {
                        const int valid = span - tile * BT < BT ? span - tile * BT : BT;
                        if (pass == 0) {
                            if ASCEND_IS_AIC {
                                CubeStep<false>(cache, nullptr, valid, K, tile);
                            }
                            if ASCEND_IS_AIV {
                                VectorStep(cache, Bytes(group.right.b), valid, nullptr, nullptr, tile);
                            }
                            AdvanceA(group, tile, valid, start == 0 && tile == 0);
                        } else {
                            if ASCEND_IS_AIC {
                                const int t = seg.start + start + tile * BT;
                                CubeStep(cache, output + (t * heads + h) * K * 2, valid, heads * K, tile);
                            }
                            if ASCEND_IS_AIV {
                                VectorStep(cache, Bytes(group.left.b), valid, nullptr, nullptr, tile);
                            }
                        }
                    }
                }
            }
        }
    }
}
} // namespace FlashKdaCp
