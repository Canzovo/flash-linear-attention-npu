# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Verify the ordered exclusive prefix with symbolic, noncommuting leaves."""
import pytest

from matrix import cases


def simulate(first):
    world = len(first)
    saved = {(i, 0): [i] for i in range(world)}
    version = [0] * world
    for level in range(3):
        step = 1 << level
        for i in range(world):
            mid = (i & -step) - 1
            if not i & step or first[i] > mid:
                continue
            left = max((d + 1 for d in range(level)
                        if mid & (1 << d) and first[i] < (mid & -(1 << d))), default=0)
            saved[i, level + 1] = saved[mid, left] + saved[i, version[i]]
            version[i] = level + 1
    local = [saved[i, version[i]] for i in range(world)]
    state = {i: local[i - 1] for i in range(8, world, 8) if first[i] < i}
    for d in range(4):
        stride = 8 << d
        old = state.copy()
        sends = {i + stride for i in old if i + stride < world and first[i + stride] < i}
        receives = {i for i in old if i - stride > first[i - 1]}
        assert sends == receives
        for i in receives:
            state[i] = old[i - stride] + old[i]
    for i in range(world):
        base = i // 8 * 8
        entry = state[base] if first[i] < base else []
        if first[i] != i and i > base:
            entry = entry + local[i - 1]
        assert entry == list(range(first[i], i))


@pytest.mark.parametrize("world", [8, 16, 32, 64, 128])
def test_striped_prefix(world):
    for row in cases("main" if world == 8 else "extended"):
        if row["cp"] != world or (world == 8 and row["layout"] != "dense"):
            continue
        starts = [v // row["tokens"] for v in row["cu_seqlens"]]
        simulate([max(s for s in starts if s <= i) for i in range(world)])
    for boundary in range(world):
        simulate([0 if i < boundary else boundary for i in range(world)])
