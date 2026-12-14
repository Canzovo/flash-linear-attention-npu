// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kernel_operator.h"
#include "shmem.h"

namespace FlashKdaCp {
constexpr uint32_t STATE_BYTES = 128 * 128 * sizeof(float);
constexpr uint32_t LINE_BYTES = 64;
constexpr uint64_t WAIT_CYCLES = 8000000000ULL;

// One writer per slot. The two signals live on different cache lines.
// allocate zeroed symmetric memory once, before the first kernel.
struct StateChannel {
    GM_ADDR data;
    __gm__ int32_t* ready;
    __gm__ int32_t* ack;

    __aicore__ inline StateChannel(GM_ADDR slot, uint32_t bytes)
        : data(slot), ready(reinterpret_cast<__gm__ int32_t*>(slot + bytes)),
          ack(reinterpret_cast<__gm__ int32_t*>(slot + bytes + LINE_BYTES)) {}

    __aicore__ inline bool Wait(__gm__ int32_t* word, int32_t ticket) const
    {
        const auto start = AscendC::GetSystemCycle();
        while (!aclshmem_int32_test(word, ACLSHMEM_CMP_EQ, ticket)) {
            if (AscendC::GetSystemCycle() - start > WAIT_CYCLES) {
                return false;
            }
        }
        return true;
    }

    // MTE put_signal completes the payload before publishing ready.
    __aicore__ inline void Send(GM_ADDR src, uint32_t bytes, int peer, int32_t ticket) const
    {
        aclshmem_putmem_signal(data, src, bytes, ready, ticket, ACLSHMEM_SIGNAL_SET, peer);
    }

    __aicore__ inline void Release(int peer, int32_t ticket) const
    {
        aclshmemx_signal_op(ack, ticket, ACLSHMEM_SIGNAL_SET, peer);
        aclshmem_quiet();
    }
};
} // namespace FlashKdaCp
