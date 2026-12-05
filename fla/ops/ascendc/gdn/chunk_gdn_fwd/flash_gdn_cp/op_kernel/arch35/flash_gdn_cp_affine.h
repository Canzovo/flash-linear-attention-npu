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

}
#endif
