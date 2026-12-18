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

FLA_CP_HOST_DEVICE inline PrepSplit SplitPrepare(int len, int heads, int workers, int helpers, PrepUse use,
                                                bool bank, int chunk, int spareTiles)
{
    const int unit = 2 * chunk;
    if (len % unit || len < 2 * unit || !helpers || !workers) return {0, 0};
    const int jobs = len / unit;
    const int perWave = use == PrepUse::Pair ? 2 * workers : workers;
    const int waves = (heads + perWave - 1) / perWave;
    const int active = heads < workers ? heads : workers;
    const int fan = (active + helpers - 1) / helpers;
    const int prep = use == PrepUse::Pair ? 2 * TileWork::Prepare : TileWork::Prepare;
    const int consume = use == PrepUse::Summary ? TileWork::Summary : (use == PrepUse::Entry ? 0 :
                        (use == PrepUse::Pair ? TileWork::Pair :
                         (use == PrepUse::Columns ? TileWork::Columns : TileWork::Direct)));
    // Count two chunks per job. Summary fetches one chunk before the join.
    const int budget = 2 * jobs * (prep + consume) - (use == PrepUse::Summary ? consume : 0);
    const int denom = 2 * (prep + consume + fan * prep);
    int suffix = budget / denom;
    int front = 0;
    if (bank && waves > 1 && suffix > 0) {
        const int available = jobs * TileWork::Direct + suffix * consume;
        const int capacity = available / (fan * prep);
        front = capacity < spareTiles / 2 ? capacity : spareTiles / 2;
        if (front > jobs - suffix - 1) front = jobs - suffix - 1;
        suffix = (budget - 2 * prep * front * (waves - 1) / waves) / denom;
        if (suffix <= 0) return {0, 0};
    }
    return {suffix * unit, front * unit};
}
} // namespace FlashKdaCp
#undef FLA_CP_HOST_DEVICE
