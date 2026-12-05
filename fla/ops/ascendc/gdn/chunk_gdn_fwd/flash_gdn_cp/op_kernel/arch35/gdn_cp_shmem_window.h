/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository for the full text.
 */
#ifndef FLASH_GDN_CP_SHMEM_WINDOW_H
#define FLASH_GDN_CP_SHMEM_WINDOW_H

#include <cstdint>

namespace FlashGdnCp {
constexpr uint64_t kStateDim = 128;
constexpr uint64_t kMatrixElements = kStateDim * kStateDim;
constexpr uint64_t kRecordBytes = 2 * kMatrixElements * sizeof(float);
constexpr uint64_t kSignalStride = 256;

// One independently credited mailbox per (source rank, slot) and receiver.
// Receivers write ACK to the corresponding (peer rank, slot) cell in the sender's window.
struct ShmemWindow {
    uint64_t rankCount;
    uint64_t depth;
    uint64_t headsPerSlot;

    constexpr uint64_t Ready(uint64_t rank, uint64_t slot) const
    {
        return (rank * depth + slot) * kSignalStride;
    }
    constexpr uint64_t Ack(uint64_t rank, uint64_t slot) const
    {
        return Ready(rank, slot) + rankCount * depth * kSignalStride;
    }
    constexpr uint64_t Tx(uint64_t slot) const
    {
        return 2 * rankCount * depth * kSignalStride + slot * headsPerSlot * kRecordBytes;
    }
    constexpr uint64_t Rx(uint64_t rank, uint64_t slot) const
    {
        return Tx(depth) + (rank * depth + slot) * headsPerSlot * kRecordBytes;
    }
    constexpr uint64_t Bytes() const
    {
        return Rx(rankCount, 0);
    }
};
}
#endif
