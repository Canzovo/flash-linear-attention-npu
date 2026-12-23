// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "op_api/flash_kda_cp.h"
#include "../op_kernel/prepare_policy.h"

namespace FlashKdaCp {
struct ForwardArgs {
    aclrtStream stream;
    uint64_t ffts;
    uint8_t *arena, *q, *k, *v, *g, *beta, *aLog, *out, *meta;
    int epoch;
    uint8_t *extension = nullptr;
};

template<int RouteId, int Primary, PrepPolicy Policy, bool UseMultiRoot = false, bool Ragged = false>
void LaunchVariant(const ForwardArgs &a)
#ifndef FLA_CP_SEPARATE_VARIANTS
{
    static_assert(!UseMultiRoot || (RouteId == FLASH_KDA_CP_SCAN && Primary % 8 == 0));
    static_assert(!Ragged || RouteId == FLASH_KDA_CP_COLUMNS || RouteId == FLASH_KDA_CP_PAIRED);
    constexpr int aux = ArenaGroups - Primary;
    if constexpr (RouteId == FLASH_KDA_CP_COLUMNS) {
        KdaCpColumns<TEST_GATE, Primary, Policy, Ragged>
            <<<ArenaGroups, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog,
                                                a.out, a.meta, a.epoch);
    } else {
        constexpr bool cut = RouteId != FLASH_KDA_CP_SCAN;
        constexpr bool pair = RouteId == FLASH_KDA_CP_PAIRED;
        KdaCpScan<TEST_GATE, 0, cut, aux, pair, Primary, Policy, UseMultiRoot, Ragged>
            <<<ArenaGroups, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog,
                                                a.out, a.meta, a.epoch, Primary
#ifdef FLA_CP_SCAN_VARIANT
                                                , a.extension
#endif
                                                );
    }
}
#else
;
#endif
} // namespace FlashKdaCp
