// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>

namespace KcpShmem {
constexpr uint32_t kContextMagic = 0x4b435053;
constexpr uint32_t kContextVersion = 2;
constexpr uint32_t kContextWords = 32;
constexpr uint32_t kContextRank = 2;
constexpr uint32_t kContextGroupSize = 3;
constexpr uint32_t kContextPeer = 4;
constexpr uint32_t kContextPeerCount = 8;
constexpr uint32_t kContextArena = 12;
constexpr uint32_t kContextArenaSize = 14;
constexpr uint32_t kContextFfts = 16;
constexpr uint32_t kContextReverseOffset = 18;
constexpr uint32_t kContextReverseBytes = 19;

// Device ABI for the session-owned forward window and per-batch metadata.
constexpr int64_t kSessionMagic = 0x4b435043;
constexpr int64_t kSessionVersion = 1;
constexpr int64_t kSessionLayout = 1;
constexpr int64_t kSessionScanLayout = 2;
constexpr uint32_t kForwardWindowHeader = 5;
constexpr uint32_t kReverseContextExtra = 3;
constexpr int64_t kReverseContextVersion = 1;
constexpr uint32_t kLine = 32;
constexpr uint32_t kSessionHeader = 8;
constexpr int32_t kBatchVersion = 1;
constexpr int32_t kBatchScanVersion = 2;
enum ExchangeMode : uint32_t {
    kExchangeNone = 0,
    kExchangeAllGather = 1,
    kExchangeScan = 2,
    kExchangeDirect = 3,
    kExchangeTrimmedGather = 4,
    // Dedicated v2 transport. Do not reinterpret any of the four legacy windows.
    kExchangeRelayV2 = 5,
    kExchangeRelayProxy = 6,
};
constexpr int32_t kBatchHeader = 5;
constexpr int32_t kBatchOffsets = 11;
constexpr int32_t kBatchOverhead = kBatchOffsets + 1;
constexpr int32_t kBatchScanOverhead = kBatchOverhead + 1;
constexpr uint32_t kMaxHostEpoch = 0x7fffffffU;
// This diagnostic state persists for the lifetime of the forward window.
constexpr uint32_t kShmemForwardError = 0xffffffffU;
}
