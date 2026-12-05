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
