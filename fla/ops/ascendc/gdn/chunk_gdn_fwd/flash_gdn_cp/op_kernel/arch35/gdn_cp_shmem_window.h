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

// Keep head records in logical order and give each batch one pair of
// independently credited cells per rank. Only the final batch can be short.
constexpr uint64_t kDenseHeadsPerBatch = 4;

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__host__ __aicore__
#endif
constexpr ShmemWindow DenseHeadWindow(uint64_t ranks, uint64_t heads)
{
    const uint64_t size = heads > 0 && heads < kDenseHeadsPerBatch ? heads : kDenseHeadsPerBatch;
    return {ranks, (heads + size - 1) / size, size};
}

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__host__ __aicore__
#endif
constexpr uint64_t DenseWindowBytes(uint64_t ranks, uint64_t heads)
{
    return DenseHeadWindow(ranks, heads).Bytes() + 3 * heads * kSignalStride;
}

struct ScanWindow {
    uint64_t rounds;
    uint64_t batches;
    uint64_t headsPerBatch;

    // READY, ACK, locally sent, locally acknowledged.
    constexpr uint64_t Signal(uint64_t kind, uint64_t round, uint64_t batch) const
    {
        return ((kind * rounds + round) * batches + batch) * kSignalStride;
    }
    constexpr uint64_t Tx(uint64_t round, uint64_t batch) const
    {
        return 4 * rounds * batches * kSignalStride + (round * batches + batch) * headsPerBatch * kRecordBytes;
    }
    constexpr uint64_t Rx(uint64_t round, uint64_t batch) const
    {
        return Tx(round + rounds, batch);
    }
    constexpr uint64_t Bytes() const
    {
        return Rx(rounds, 0);
    }
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__host__ __aicore__
#endif
constexpr ScanWindow ScanHeadWindow(uint64_t ranks, uint64_t heads)
{
    const auto dense = DenseHeadWindow(ranks, heads);
    uint64_t rounds = 0;
    for (uint64_t span = 1; span < ranks; span <<= 1) {
        ++rounds;
    }
    return {rounds, dense.depth, dense.headsPerSlot};
}

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__host__ __aicore__
#endif
constexpr uint64_t ScanWindowBytes(uint64_t ranks, uint64_t heads)
{
    const auto window = ScanHeadWindow(ranks, heads);
    return window.Bytes() + (2 * window.rounds + 1) * heads * kSignalStride;
}
}
#endif
