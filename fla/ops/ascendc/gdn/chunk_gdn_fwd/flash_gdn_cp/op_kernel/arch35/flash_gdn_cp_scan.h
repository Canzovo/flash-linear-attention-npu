/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository.
 */
#ifndef FLASH_GDN_CP_SCAN_H
#define FLASH_GDN_CP_SCAN_H

// Included in namespace FlashGdnCp after the shared mailbox helpers.
constexpr uint16_t kScanPeerReady = 12;

__aicore__ inline void WaitForScanPeer()
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(kScanPeerReady);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kScanPeerReady + GdnFwd32::kAiv1);
}

__aicore__ inline uint64_t ScanProducerFlag(const DenseLaunch &p, uint32_t version, uint32_t head, uint32_t lane)
{
    return version * 2ULL * p.valueHeads * kSignalStride + ProducerFlag(head, lane);
}

__aicore__ inline uint64_t ScanH0Flag(const DenseLaunch &p, const ScanWindow &window, uint32_t head)
{
    return (2ULL * window.rounds * p.valueHeads + head) * kSignalStride;
}

__aicore__ inline uint32_t ScanTxVersion(uint32_t rank, uint32_t round)
{
    // A truncated block is unchanged when there is no left neighbour.
    while (round > 0 && (1U << (round - 1)) > rank) {
        --round;
    }
    return round;
}

__aicore__ inline void ScanProgress(GM_ADDR arena, GM_ADDR flags, const ScanWindow &window, const DenseLaunch &p)
{
    uint32_t sends = 0;
    uint32_t acks = 0;
    for (uint32_t r = 0; r < window.rounds; ++r) {
        sends += p.rank + (1U << r) < p.ranks ? window.batches : 0;
        acks += p.rank >= (1U << r) ? window.batches : 0;
    }
    while (sends || acks) {
        for (uint32_t r = 0; r < window.rounds; ++r) {
            const uint32_t distance = 1U << r;
            const uint32_t version = ScanTxVersion(p.rank, r);
            for (uint32_t batch = 0; batch < window.batches; ++batch) {
                const uint32_t begin = batch * window.headsPerBatch;
                const uint32_t stop = begin + window.headsPerBatch;
                const uint32_t end = stop < p.valueHeads ? stop : p.valueHeads;
                GM_ADDR sent = arena + window.Signal(2, r, batch);
                GM_ADDR acked = arena + window.Signal(3, r, batch);
                if (sends && p.rank + distance < p.ranks && !HasGeneration(sent, p.generation) &&
                    BatchReady(flags + 2ULL * version * p.valueHeads * kSignalStride, p, begin, end, true)) {
                    aclshmem_putmem_signal(arena + window.Rx(r, batch), arena + window.Tx(version, batch),
                        (end - begin) * kRecordBytes,
                        reinterpret_cast<__gm__ int32_t *>(arena + window.Signal(0, r, batch)),
                        p.generation, ACLSHMEM_SIGNAL_SET, GetPe(p, p.rank + distance));
                    WriteGeneration(sent, p.generation);
                    --sends;
                }
                if (acks && p.rank >= distance && !HasGeneration(acked, p.generation) &&
                    BatchReady(flags + 2ULL * (window.rounds - 1) * p.valueHeads * kSignalStride,
                               p, begin, end, false)) {
                    aclshmemx_signal_op(
                        reinterpret_cast<__gm__ int32_t *>(arena + window.Signal(1, r, batch)),
                        p.generation, ACLSHMEM_SIGNAL_SET, GetPe(p, p.rank - distance));
                    WriteGeneration(acked, p.generation);
                    --acks;
                }
            }
        }
    }

    for (uint32_t r = 0; r < window.rounds && p.rank + (1U << r) < p.ranks; ++r) {
        for (uint32_t batch = 0; batch < window.batches; ++batch) {
            while (!HasGeneration(arena + window.Signal(1, r, batch), p.generation)) {}
        }
    }
}

__aicore__ inline GM_ADDR ScanWait(GM_ADDR arena, const ScanWindow &window, const DenseLaunch &p,
                                   uint32_t round, uint32_t head)
{
    const uint32_t batch = head / window.headsPerBatch;
    if ASCEND_IS_AIV {
        while (!HasGeneration(arena + window.Signal(0, round, batch), p.generation)) {}
    }
    return arena + window.Rx(round, batch) + (head % window.headsPerBatch) * kRecordBytes;
}

__aicore__ inline void ScanReadOffset(GM_ADDR offset, GM_ADDR result, uint32_t lane, bool add)
{
    constexpr uint32_t kRowBytes = kPrefixElements * sizeof(float);
    auto product = Ub<float>(0, kPrefixElements);
    auto value = Ub<float>(kRowBytes, kPrefixElements);
    auto dst = Gm<float>(result + lane * kRowBytes);
    Fence<HardEvent::MTE3_MTE2>();
    DataCopy(value, Gm<float>(offset + lane * kRowBytes), kPrefixElements);
    if (add) {
        Fence<HardEvent::MTE2_V>();
        CrossCoreWaitFlag<4, PIPE_V>(kPrefixProduct);
        Add(value, value, product, kPrefixElements);
        Fence<HardEvent::V_MTE3>();
    } else {
        Fence<HardEvent::MTE2_MTE3>();
    }
    DataCopy(dst, value, kPrefixElements);
    CrossCoreSetFlag<4, PIPE_MTE3>(kPrefixInput);
}

__aicore__ inline void ForwardScanSummary(GM_ADDR arena, GM_ADDR flags, const ScanWindow &window,
                                          const DenseLaunch &p, uint32_t head, uint32_t lane)
{
    if (p.rank == 0 || p.rank + 2 >= p.ranks) {
        return;
    }
    AscendC::TPipe pipe;
    constexpr uint64_t kMatrixBytes = kSquare * sizeof(float);
    const uint32_t batch = head / window.headsPerBatch;
    const uint32_t row = head % window.headsPerBatch;
    for (uint32_t r = 1; r < window.rounds && p.rank + (1U << r) < p.ranks && (1U << (r - 1)) <= p.rank; ++r) {
        GM_ADDR older = ScanWait(arena, window, p, r - 1, head);
        GM_ADDR newer = arena + window.Tx(r - 1, batch) + row * kRecordBytes;
        GM_ADDR out = arena + window.Tx(r, batch) + row * kRecordBytes;
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<4, PIPE_MTE3>(kScanPeerReady);
            ScanReadOffset(newer, out, lane, true);
            CrossCoreWaitFlag<4, PIPE_MTE3>(kPrefixProduct);
            DataCopy(Gm<float>(out + kMatrixBytes + lane * kPrefixElements * sizeof(float)),
                     Ub<float>(0, kPrefixElements), kPrefixElements);
            Fence<HardEvent::MTE3_S>();
            WriteGeneration(flags + ScanProducerFlag(p, r, head, lane), p.generation);
            CrossCoreSetFlag<4, PIPE_MTE3>(kPrefixInput);
        }
        if ASCEND_IS_AIC {
            WaitForScanPeer();
            PrefixProduct(newer + kMatrixBytes, older);
            WaitForPrefixRows();
            PrefixProduct(newer + kMatrixBytes, older + kMatrixBytes);
            WaitForPrefixRows();
            Fence<HardEvent::MTE2_S>();
        }
    }
}

__aicore__ inline void BuildScanInitial(GM_ADDR arena, GM_ADDR flags, GM_ADDR initial, const ScanWindow &window,
                                       const DenseLaunch &p, uint32_t head, uint32_t lane)
{
    GM_ADDR state = initial + head * kSquare * sizeof(float);
    bool initialized = false;
    // The largest hop is the oldest block. Compose toward the local rank.
    for (uint32_t remaining = window.rounds; remaining > 0; --remaining) {
        const uint32_t round = remaining - 1;
        if ((1U << round) > p.rank) {
            continue;
        }
        GM_ADDR input = ScanWait(arena, window, p, round, head);
        if ASCEND_IS_AIV {
            if (initialized) {
                CrossCoreSetFlag<4, PIPE_MTE3>(kScanPeerReady);
            }
            ScanReadOffset(input, state, lane, initialized);
        }
        if ASCEND_IS_AIC {
            if (initialized) {
                WaitForScanPeer();
                PrefixProduct(input + kSquare * sizeof(float), state);
            }
            WaitForPrefixRows();
            Fence<HardEvent::MTE2_S>();
        }
        initialized = true;
    }
    if ASCEND_IS_AIC {
        WriteGeneration(flags + ScanH0Flag(p, window, head), p.generation);
    }
    if ASCEND_IS_AIV {
        Fence<HardEvent::MTE3_S>();
    }
}
#endif
