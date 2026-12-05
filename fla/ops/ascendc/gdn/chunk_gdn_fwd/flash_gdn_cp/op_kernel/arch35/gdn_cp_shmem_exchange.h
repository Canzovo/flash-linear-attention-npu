/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository.
 */
#ifndef FLASH_GDN_CP_SHMEM_EXCHANGE_H
#define FLASH_GDN_CP_SHMEM_EXCHANGE_H

#include "gdn_cp_shmem_window.h"
#include "shmem.h"

namespace FlashGdnCp {
// A single progress AIV owns each peer/mailbox. This synchronous transport
// relies on put-with-signal's payload-before-notification contract.
class ShmemMailbox {
public:
    __aicore__ inline ShmemMailbox(GM_ADDR arena, ShmemWindow layout, int32_t rank)
        : arena_(arena), layout_(layout), rank_(rank) {}

    __aicore__ inline bool TrySend(uint32_t peerRank, int32_t peerPe, uint32_t slot, uint32_t heads,
                                    int32_t generation, int32_t previousGeneration)
    {
        if (previousGeneration > 0 && !HasAck(peerRank, slot, previousGeneration)) {
            return false;
        }
        aclshmem_putmem_signal(arena_ + layout_.Rx(rank_, slot), arena_ + layout_.Tx(slot),
                              heads * kRecordBytes, Signal(layout_.Ready(rank_, slot)),
                              generation, ACLSHMEM_SIGNAL_SET, peerPe);
        return true;
    }

    __aicore__ inline GM_ADDR TryReceive(uint32_t sourceRank, uint32_t slot, int32_t generation)
    {
        if (!aclshmem_int32_test(Signal(layout_.Ready(sourceRank, slot)), ACLSHMEM_CMP_EQ, generation)) {
            return nullptr;
        }
        return arena_ + layout_.Rx(sourceRank, slot);
    }

    // Call after the last reader or after a private copy is visible.
    __aicore__ inline void Acknowledge(int32_t sourcePe, uint32_t slot, int32_t generation)
    {
        aclshmemx_signal_op(Signal(layout_.Ack(rank_, slot)), generation, ACLSHMEM_SIGNAL_SET, sourcePe);
    }

    __aicore__ inline bool HasAck(uint32_t peerRank, uint32_t slot, int32_t generation)
    {
        return aclshmem_int32_test(Signal(layout_.Ack(peerRank, slot)), ACLSHMEM_CMP_EQ, generation) != 0;
    }

private:
    __aicore__ inline __gm__ int32_t *Signal(uint64_t offset)
    {
        return reinterpret_cast<__gm__ int32_t *>(arena_ + offset);
    }

    GM_ADDR arena_;
    ShmemWindow layout_;
    int32_t rank_;
};
}
#endif
