/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository.
 */
#ifndef FLASH_GDN_CP_PREFIX_H
#define FLASH_GDN_CP_PREFIX_H

namespace FlashGdnCp {
constexpr uint32_t kPrefixRows = kDim / 2;
constexpr uint32_t kPrefixElements = kPrefixRows * kDim;
// The summary has consumed these events before the prefix starts.
constexpr uint16_t kPrefixInput = GdnFwd32::kFlagH;
constexpr uint16_t kPrefixProduct = GdnFwd32::kFlagP;

__aicore__ inline void WaitForPrefixRows()
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(kPrefixInput);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kPrefixInput + GdnFwd32::kAiv1);
}

__aicore__ inline void PrefixProduct(GM_ADDR matrix, GM_ADDR state)
{
    constexpr uint32_t kLhsBytes = kPrefixElements * sizeof(float);
    auto lhsL1 = LocalTensor<float>(TPosition::A1, 0, kPrefixElements);
    auto rhsL1 = LocalTensor<float>(TPosition::B1, kLhsBytes, kSquare);
    auto lhsL0 = LocalTensor<float>(TPosition::A2, 0, kPrefixElements);
    auto rhsL0 = LocalTensor<float>(TPosition::B2, 0, kSquare);
    auto tile = LocalTensor<float>(TPosition::CO1, 0, kPrefixElements);
    auto product = Ub<float>(0, kPrefixElements);

    DataCopy(rhsL1, Gm<float>(state), Nd2NzParams{1, kDim, kDim, 0, kDim, kDim, 1, 0});
    for (uint8_t lane = 0; lane < 2; ++lane) {
        auto lhs = Gm<float>(matrix + lane * kLhsBytes);
        // E and M occupy separate, contiguous matrices in each head's record.
        DataCopy(lhsL1, lhs, Nd2NzParams{1, kPrefixRows, kDim, 0, kDim, kPrefixRows, 1, 0});
        Fence<HardEvent::MTE2_MTE1>();
        constexpr uint16_t kC0 = 32 / sizeof(float);
        LoadData(lhsL0, lhsL1, LoadData2DParamsV2{
            0, 0, kPrefixRows / 16, kDim / kC0, kPrefixRows / 16, kPrefixRows / 16, false, 0});
        if (lane == 0) {
            LoadData(rhsL0, rhsL1, LoadData2DParamsV2{
                0, 0, kDim / 16, kDim / kC0, kDim / 16, kDim / 16, true, 0});
        }
        Fence<HardEvent::MTE1_MTE2>();
        Fence<HardEvent::MTE1_M>();
        MmadParams mm{kPrefixRows, kDim, kDim, 0, false, true};
        mm.disableGemv = true;
        Mmad(tile, lhsL0, rhsL0, mm);
        Fence<HardEvent::M_MTE1>();
        Fence<HardEvent::M_FIX>();
        GdnFwd32::FixpipeFp32Ub(product, tile, kPrefixRows, kDim, lane);
        CrossCoreSetFlag<4, PIPE_FIX>(kPrefixProduct + lane * GdnFwd32::kAiv1);
        Fence<HardEvent::FIX_M>();
    }
}

__aicore__ inline void PrefixMoveRows(GM_ADDR summary, uint64_t sourceStride, uint32_t sources, GM_ADDR state,
                                     uint32_t lane)
{
    constexpr uint32_t kRowsBytes = kPrefixElements * sizeof(float);
    auto product = Ub<float>(0, kPrefixElements);
    auto offset = Ub<float>(kRowsBytes, kPrefixElements);
    auto output = Gm<float>(state + lane * kRowsBytes);
    for (uint32_t source = 0; source < sources; ++source) {
        Fence<HardEvent::MTE3_MTE2>();
        DataCopy(offset, Gm<float>(summary + source * sourceStride + lane * kRowsBytes), kPrefixElements);
        if (source == 0) {
            Fence<HardEvent::MTE2_MTE3>();
            DataCopy(output, offset, kPrefixElements);
        } else {
            Fence<HardEvent::MTE2_V>();
            CrossCoreWaitFlag<4, PIPE_V>(kPrefixProduct);
            Add(offset, product, offset, kPrefixElements);
            Fence<HardEvent::V_MTE3>();
            DataCopy(output, offset, kPrefixElements);
        }
        // The next M consumes these rows, or the last signal releases RX.
        CrossCoreSetFlag<4, PIPE_MTE3>(kPrefixInput);
    }
}
}
#endif
