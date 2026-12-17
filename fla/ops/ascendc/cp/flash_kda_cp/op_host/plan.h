// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "op_api/flash_kda_cp.h"

namespace FlashKdaCp::Host {
constexpr int MaxRanks = 128;
constexpr int MaxSegments = 64;
constexpr int Levels = 7;
constexpr int HeaderWords = 3 + 5 * MaxSegments;
constexpr int MaxWords = HeaderWords + 2 * Levels * MaxSegments;

struct Plan {
    int32_t route;
    int32_t localFirst;
    int32_t longest;
    int32_t words;
    int32_t meta[MaxWords];
    int32_t primary;
};

int ChoosePrimary(int cp, int heads, int tokens, int route = FLASH_KDA_CP_DIRECT);
bool ValidTopology(const FlashKdaCpTopology &topology, bool &singleHost);
bool BuildPlan(const FlashKdaCpTopology &topology, const FlashKdaCpShape &shape, Plan &plan);
} // namespace FlashKdaCp::Host
