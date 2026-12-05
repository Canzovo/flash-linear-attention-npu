/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository.
 */
#ifndef FLASH_GDN_CP_AFFINE_H
#define FLASH_GDN_CP_AFFINE_H

#include "kernel_operator.h"

namespace FlashGdnCp {
constexpr uint32_t kDim = 128;
constexpr uint32_t kChunk = 32;
constexpr uint32_t kSquare = kDim * kDim;
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Fence()
{
    const auto id = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline LocalTensor<T> Ub(uint32_t offset, uint32_t elems)
{
    return LocalTensor<T>(TPosition::VECIN, offset, elems);
}

template <typename T>
__aicore__ inline GlobalTensor<T> Gm(GM_ADDR ptr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return tensor;
}

__aicore__ inline void WriteGeneration(GM_ADDR addr, int32_t generation)
{
    auto signal = Gm<int32_t>(addr);
    signal.SetValue(0, generation);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(signal);
}

// FP32 reference implementation for the segment summary. The state is
// resident across 32-token tiles. Each AIV owns either the E or M matrix.
class AffineSummary {
public:
    __aicore__ inline void Run(GM_ADDR key, GM_ADDR value, GM_ADDR gate,
                              GM_ADDR beta, GM_ADDR result, uint32_t length, bool linear)
    {
        const auto state = Ub<float>(0, kSquare);
        const auto kHalf = Ub<bfloat16_t>(65536, kChunk * kDim);
        const auto kFloat = Ub<float>(73728, kChunk * kDim);
        const auto vHalf = Ub<bfloat16_t>(90112, kChunk * kDim);
        const auto vFloat = Ub<float>(98304, kChunk * kDim);
        const auto betaHalf = Ub<bfloat16_t>(114688, kChunk);
        const auto betaFloat = Ub<float>(114816, kChunk);
        const auto decay = Ub<float>(114944, kChunk);
        const auto proj = Ub<float>(115072, kDim);
        const auto reduceWork = Ub<float>(115584, kDim);
        const auto norm = Ub<float>(116096, 8);

        Duplicate(state, 0.0f, kSquare);
        if (linear) {
            Fence<HardEvent::V_S>();
            for (uint32_t row = 0; row < kDim; ++row) {
                state.SetValue(row * (kDim + 1), 1.0f);
            }
            Fence<HardEvent::S_V>();
        }
        const auto keys = Gm<bfloat16_t>(key);
        const auto values = Gm<bfloat16_t>(value);
        const auto gates = Gm<float>(gate);
        const auto betas = Gm<bfloat16_t>(beta);
        for (uint32_t begin = 0; begin < length; begin += kChunk) {
            const uint32_t valid = (length - begin < kChunk) ? length - begin : kChunk;
            const uint32_t tileElems = valid * kDim;
            Duplicate(decay, 0.0f, kChunk);
            Duplicate(betaFloat, 0.0f, kChunk);
            PipeBarrier<PIPE_V>();
            Cast(betaHalf, betaFloat, RoundMode::CAST_RINT, kChunk);
            Fence<HardEvent::V_MTE2>();
            DataCopy(kHalf, keys[static_cast<uint64_t>(begin) * kDim], tileElems);
            if (!linear) {
                DataCopy(vHalf, values[static_cast<uint64_t>(begin) * kDim], tileElems);
            }
            CopyTail(decay, gates[begin], valid);
            CopyTail(betaHalf, betas[begin], valid);
            Fence<HardEvent::MTE2_V>();
            Cast(kFloat, kHalf, RoundMode::CAST_NONE, tileElems);
            if (!linear) {
                Cast(vFloat, vHalf, RoundMode::CAST_NONE, tileElems);
            }
            Cast(betaFloat, betaHalf, RoundMode::CAST_NONE, kChunk);
            Exp(decay, decay, kChunk);
            PipeBarrier<PIPE_V>();
            Muls(betaFloat, betaFloat, -1.0f, kChunk);
            PipeBarrier<PIPE_V>();
            Exp(betaFloat, betaFloat, kChunk);
            PipeBarrier<PIPE_V>();
            Adds(betaFloat, betaFloat, 1.0f, kChunk);
            Duplicate(proj, 1.0f, kChunk);
            PipeBarrier<PIPE_V>();
            Div(betaFloat, proj, betaFloat, kChunk);
            Fence<HardEvent::V_S>();
            for (uint32_t i = 0; i < valid; ++i) {
                const auto kt = kFloat[i * kDim];
                Mul(proj, kt, kt, kDim);
                PipeBarrier<PIPE_V>();
                ReduceSum(norm, proj, reduceWork, kDim);
                PipeBarrier<PIPE_V>();
                Adds(norm, norm, 1e-6f, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(norm, norm, 8);
                Fence<HardEvent::V_S>();
                Muls(kt, kt, norm.GetValue(0), kDim);
                PipeBarrier<PIPE_V>();
                Cast(kHalf[i * kDim], kt, RoundMode::CAST_RINT, kDim);
                PipeBarrier<PIPE_V>();
                Cast(kt, kHalf[i * kDim], RoundMode::CAST_NONE, kDim);
                Fence<HardEvent::V_S>();
                const float dt = decay.GetValue(i);
                const float bt = betaFloat.GetValue(i);
                UpdateState(state, kt, vFloat[i * kDim], dt, bt, linear);
                PipeBarrier<PIPE_V>();
            }
        }
        auto target = Gm<float>(result);
        Fence<HardEvent::V_MTE3>();
        DataCopy(target, state, kSquare);
        Fence<HardEvent::MTE3_S>();
    }

private:
    __aicore__ inline static void UpdateState(LocalTensor<float> state, LocalTensor<float> key,
                                              LocalTensor<float> value, float decay, float beta, bool linear)
    {
        using namespace AscendC::Reg;
        auto stateAddr = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
        auto keyAddr = reinterpret_cast<__ubuf__ float *>(key.GetPhyAddr());
        auto valueAddr = reinterpret_cast<__ubuf__ float *>(value.GetPhyAddr());
        constexpr uint32_t lanes = 64;
        constexpr uint16_t rows = kDim;
        __VEC_SCOPE__
        {
            MaskReg mask = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> dotLo, dotHi, hLo, hHi, keyValue;
            Duplicate(dotLo, 0.0f, mask);
            Duplicate(dotHi, 0.0f, mask);
            for (uint16_t row = 0; row < rows; ++row) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(keyValue, keyAddr + row);
                LoadAlign(hLo, stateAddr + row * kDim);
                LoadAlign(hHi, stateAddr + row * kDim + lanes);
                MulAddDst(dotLo, hLo, keyValue, mask);
                MulAddDst(dotHi, hHi, keyValue, mask);
            }
            Muls(dotLo, dotLo, -decay, mask);
            Muls(dotHi, dotHi, -decay, mask);
            if (!linear) {
                LoadAlign(hLo, valueAddr);
                LoadAlign(hHi, valueAddr + lanes);
                Add(dotLo, dotLo, hLo, mask);
                Add(dotHi, dotHi, hHi, mask);
            }
            Muls(dotLo, dotLo, beta, mask);
            Muls(dotHi, dotHi, beta, mask);
            for (uint16_t row = 0; row < rows; ++row) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(keyValue, keyAddr + row);
                LoadAlign(hLo, stateAddr + row * kDim);
                LoadAlign(hHi, stateAddr + row * kDim + lanes);
                Muls(hLo, hLo, decay, mask);
                Muls(hHi, hHi, decay, mask);
                MulAddDst(hLo, dotLo, keyValue, mask);
                MulAddDst(hHi, dotHi, keyValue, mask);
                StoreAlign(stateAddr + row * kDim, hLo, mask);
                StoreAlign(stateAddr + row * kDim + lanes, hHi, mask);
            }
        }
    }

    template <typename T>
    __aicore__ inline static void CopyTail(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t valid)
    {
        if (valid == kChunk) {
            DataCopy(dst, src, valid);
            return;
        }
        const uint32_t width = 32 / sizeof(T);
        const uint8_t pad = static_cast<uint8_t>((width - valid % width) % width);
        DataCopyExtParams params{1, valid * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padding{pad != 0, 0, pad, static_cast<T>(0)};
        DataCopyPad(dst, src, params, padding);
    }
};

// Compute the incoming state, applying each source in token order. The
// first source starts at zero and contributes exactly its E.
__aicore__ inline void AffinePrefix(GM_ADDR buffer, uint64_t sourceStride, uint32_t sources, GM_ADDR result)
{
    const auto oldState = Ub<float>(0, kSquare);
    const auto newState = Ub<float>(65536, kSquare);
    const auto matrix = Ub<float>(131072, kSquare);
    const auto partial = Ub<float>(196608, kDim);
    DataCopy(oldState, Gm<float>(buffer), kSquare);
    Fence<HardEvent::MTE2_V>();
    for (uint32_t i = 1; i < sources; ++i) {
        auto src = Gm<float>(buffer + i * sourceStride);
        Fence<HardEvent::V_MTE2>();
        DataCopy(newState, src, kSquare);
        DataCopy(matrix, src[kSquare], kSquare);
        Fence<HardEvent::MTE2_V>();
        Fence<HardEvent::V_S>();
        for (uint32_t row = 0; row < kDim; ++row) {
            auto out = newState[row * kDim];
            for (uint32_t j = 0; j < kDim; ++j) {
                Muls(partial, oldState[j * kDim], matrix.GetValue(row * kDim + j), kDim);
                PipeBarrier<PIPE_V>();
                Add(out, out, partial, kDim);
                PipeBarrier<PIPE_V>();
            }
        }
        Adds(oldState, newState, 0.0f, kSquare);
    }
    auto out = Gm<float>(result);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, oldState, kSquare);
    Fence<HardEvent::MTE3_S>();
}
}
#endif
