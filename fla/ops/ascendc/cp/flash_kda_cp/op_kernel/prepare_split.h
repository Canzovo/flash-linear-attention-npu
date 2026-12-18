// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "prepare_policy.h"

#ifndef FLA_CP_HOST_DEVICE
#define FLA_CP_HOST_DEVICE
#endif

namespace FlashKdaCp {
struct PrepSplit {
    int tail;
    int front;
};

enum class PrepUse { Direct, Pair, Columns, Summary, Entry };

// Geometry in chunk-square tiles. A contraction is a chunk-cube product.
// Compare resource counts by their maximum; these are ranks, not cycles.
namespace TileWork {
constexpr int Chunk = 64;
constexpr int Dim = 128;
constexpr int D = Dim / Chunk;
constexpr int H = D * D;
constexpr int State = 2 * H; // FP32 in BF16 tiles
constexpr int Max(int a, int b) { return a > b ? a : b; }
// Q,K,V,gate,beta -> W,U,Kg,Qg,Aqk. Round a partial vector up to one tile.
constexpr int Prepare = Max(4 * D + 1, (4 * D + 1) + (4 * D + 1));
// W,Kg,Qg,Aqk are shared for Columns. U and output are private.
// Each step publishes a BF16 shadow and reads a FP32 delta.
constexpr int Shared = 3 * D + 1;
constexpr int Private = 2 * D + H + State;
constexpr int Products = 3 * H + D;
constexpr int Step = Max(Products, Shared + Private);
constexpr int Update = 3 * H; // cast, scale and add on a full state
constexpr int Direct = Step + Update;
// Independent heads overlap the state update with their partner's step.
constexpr int Pair = 2 * Max(Step, Update);
constexpr int Columns = Max(Max(Products, 2 * Shared + Private), Update);
constexpr int Summary = Max(4 * H, 2 * State * 2); // read and write A,B
constexpr int Compose = Max(2 * H * D, (4 + 2) * State);
} // namespace TileWork

// One job covers a pair of chunks. A helper produces the suffix
// serially for all owners in its fan. The producer loads cross at
// jobs/(fan+1). At a tie release the main group earlier, unless doing
// so would introduce the first handshake for this window.
FLA_CP_HOST_DEVICE inline int BalancedSuffix(int jobs, int fan, PrepPolicy mode)
{
    if (mode == PrepPolicy::None || jobs < 2 || fan <= 0) return 0;
    const int lo = jobs / (fan + 1);
    const int hi = (jobs + fan) / (fan + 1);
    if (mode == PrepPolicy::Floor) return lo;
    if (mode == PrepPolicy::Ceil) return hi;
    const int main = jobs - lo;
    const int helper = hi * fan;
    return helper < main || (helper == main && lo) ? hi : lo;
}

FLA_CP_HOST_DEVICE inline PrepSplit SplitPrepare(int len, int heads, int workers, int helpers, PrepUse use,
                                                bool bank, int chunk, int spareTiles,
                                                PrepPolicy mode = PrepPolicy::Mixed)
{
    const int unit = 2 * chunk;
    if (len % unit || len < 2 * unit || !helpers || !workers) return {0, 0};
    const int jobs = len / unit;
    // The last partial wave uses the same split as its predecessor.
    // Both producer and consumer must address the same prefetch bank.
    const int fan = (workers + helpers - 1) / helpers;
    const int suffix = BalancedSuffix(jobs, fan, mode);
    int front = 0;
    if (bank && heads > workers && suffix && (use == PrepUse::Summary || use == PrepUse::Entry)) {
        const int spare = jobs - suffix - fan * suffix;
        if (spare > 0) {
            const int capacity = spare / fan;
            front = capacity < spareTiles / 2 ? capacity : spareTiles / 2;
            if (front > jobs - suffix - 1) front = jobs - suffix - 1;
        }
    }
    return {suffix * unit, front * unit};
}
} // namespace FlashKdaCp
#undef FLA_CP_HOST_DEVICE
