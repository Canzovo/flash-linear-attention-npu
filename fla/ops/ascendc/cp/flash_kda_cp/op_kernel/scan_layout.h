// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

namespace FlashKdaCp {
// Three local levels over eight consecutive ranks. Up to 16 stripes
// need at most four inter-stripe distances. The single-piece descriptor
// occupies words [8,24) of the otherwise unused segment array.
namespace MultiRootLayout {
constexpr int Width = 8;
constexpr int Levels = 4;
constexpr int Rank = 0;
constexpr int Stripes = 1;
constexpr int First = 2;
constexpr int Previous = First + Width;
constexpr int Active = Previous + 1;
constexpr int Forward = Active + 1;
constexpr int Words = Forward + Levels;
constexpr int MatrixSlots = 5;
constexpr int Lanes = 4 * MatrixSlots + 2;
constexpr bool EligibleWorld(int world)
{
    // With just two stripes, no inter-stripe doubling is needed.
    // At intermediate sizes the extra scatter and gather cost more.
    return world % Width == 0 && (world == 2 * Width || world >= 8 * Width);
}
} // namespace MultiRootLayout

namespace ScanTail {
// Additional tiles for the private, replay-free second window.
constexpr int ExtraTiles(int length, int block, int resident, int main)
{
    if (length <= resident * block || length > 4 * main * block) return 0;
    return (length <= 2 * main * block ? 2 : 4) * main - resident;
}
} // namespace ScanTail
} // namespace FlashKdaCp
