// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>

// Every group reuses two prepared chunks and its bounded scratch for all heads.
// One 304 KiB prepare slot, 208 KiB state/intermediates and two 56.5 KiB chunks.
// Relay controls live in SHMEM and do not need a separate GM control allocation.
constexpr uint32_t kOwnerGroupsBytes = (304 + 208 + 113) * 1024;
constexpr uint32_t kOwnerBand = 2;
static_assert(20 * kOwnerGroupsBytes <= (16U << 20));
struct FlashKdaCpA2Tiling {
    uint32_t tokens;
    uint32_t ranks;
    uint32_t segments;
    uint32_t heads;
    uint32_t workers;
    uint32_t controlWorker;
    uint32_t epoch;
    uint32_t gateFlags;
    uint32_t hasBias;
    uint32_t saveFinal;
    uint32_t useInputStrides;
    uint32_t preNumRanks;
    uint32_t postNumRanks;
    uint32_t exchangeMode;
    float queryScale;
    float lowerBound;
    uint32_t saveTraining;
    uint32_t disableRecompute;
    uint32_t savedChunks;
    uint64_t inputStrides[5][3];
    uint64_t systemWorkspace;
    uint32_t sharedHeads;
};
