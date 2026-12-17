// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#ifndef FLA_CP_HOST_DEVICE
#define FLA_CP_HOST_DEVICE
#endif

namespace FlashKdaCp {
struct PrepSplit {
    int tail;
    int front;
};

enum class PrepUse { Direct, Pair, Columns, Summary, Entry };

FLA_CP_HOST_DEVICE inline PrepSplit SplitPrepare(int len, int heads, int workers, int helpers, PrepUse use,
                                                bool bank, int chunk, int spareTiles, bool pipeline = false)
{
    const int unit = 2 * chunk;
    if (len % unit || len < 2 * unit || !helpers || !workers) return {0, 0};
    const int jobs = len / unit;
    const int perWave = use == PrepUse::Pair ? 2 * workers : workers;
    const int waves = (heads + perWave - 1) / perWave;
    const int active = heads < workers ? heads : workers;
    const int fan = (active + helpers - 1) / helpers;
    const int prep = use == PrepUse::Pair ? 707 : (use == PrepUse::Columns ? 631 : 651);
    const int consume = use == PrepUse::Summary ? 519 : (use == PrepUse::Entry ? 0 :
                        (use == PrepUse::Pair ? 169 : (use == PrepUse::Columns ? 235 : 309)));
    // A startup per extra worker. The summary prefetch reads one tile
    // before the normal join. Common startup on both paths cancels.
    const int setup = (fan - 1) * 775;
    const int lag = setup + (use == PrepUse::Summary ? consume / 2 : 0);
    const int rate = prep + consume;
    const int denom = rate + fan * prep;
    const int budget = jobs * rate - lag;
    if (budget <= 0) return {0, 0};
    int suffix = budget / denom;
    int front = 0;
    if (bank && waves > 1 && suffix > 0) {
        // Only a later head can use the idle interval after the current
        // suffix. Count the remaining summary and output, excluding all
        // communication delays. A prior wave owns the opposite bank.
        const int spare = spareTiles / 2;
        // During the scan the helper can start the following prefix.
        // Budget an extra quarter of summary work and hide the team startup.
        const int extra = pipeline && use == PrepUse::Summary ? fan * 775 + jobs * consume / 4 : 0;
        const int available = jobs * 309 + suffix * consume - fan * 775 + extra;
        if (available > 0) {
            const int capacity = available / (fan * prep);
            front = capacity < spare ? capacity : spare;
            if (front > jobs - suffix - 1) front = jobs - suffix - 1;
            // First wave has no early work. Charge only the waves that
            // actually use the prefix. Both partners derive the same split.
            suffix = (budget - prep * front * (waves - 1) / waves) / denom;
            if (suffix <= 0) return {0, 0};
        }
    }
    return {suffix * unit, front * unit};
}
} // namespace FlashKdaCp
#undef FLA_CP_HOST_DEVICE
