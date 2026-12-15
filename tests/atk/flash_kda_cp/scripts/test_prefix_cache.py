# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
from dataclasses import replace

import pytest

from prefix_cache import BANK, RATIOS, RESIDENT, TILE, arena_bytes, partitions, replay, rows


@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("heads", [32, 64, 96])
def test_resident_lengths(heads, ratio):
    for tokens in range(512, 8193, 128):
        parts = partitions(heads, tokens, ratio)
        replay(parts)
        assert len(parts) == heads // 16
        for wave, part in enumerate(parts):
            assert part.prefix % 2 == part.middle % 2 == part.suffix % 2 == 0
            assert part.prefix + part.middle + part.suffix == tokens // 64
            assert 0 <= part.prefix <= part.suffix <= 32
            assert part.middle >= tokens // 128
            assert part.bank == wave % 2
            assert all(0 <= t < 160 for t in part.locations())


def test_no_overwrite_before_last_read():
    first, second = partitions(32, 8192, (1, 4))
    with pytest.raises(ValueError, match="live tile"):
        replay([first, replace(second, bank=0)])


def test_gates_for_ordinary_schedule():
    for n in (63, 64, 65, 128, 384, 511, 513, 8191, 8193, 8320, 16384):
        assert not partitions(32, n, (1, 8))
    assert not partitions(96, 8192, (1, 4), segments=2)
    with pytest.raises(ValueError):
        partitions(96, 8192, (1, 2))


def test_allocation_and_work():
    # Cross-head overlap is limited to the primary bank size.
    assert arena_bytes() == 16 * (11587584 + 787456 - 229376) + 4 * 626688 + 131072
    assert arena_bytes() < 192 << 20
    table = list(rows())
    assert len(table) == 144
    for r in table:
        assert 4 * r["middle"] + r["per_helper"] == 4 * r["tiles"]
    assert [r["prefix"] for r in table if r["wave"] == 1 and r["heads"] == 96
            and r["tokens"] == 8192] == [16, 24, 28, 32]


@pytest.mark.parametrize("assisted", [False, True])
def test_long_summary_replay(assisted):
    """Keep the first and last batches live, including a partial last tile."""
    full = RESIDENT + BANK
    for tiles in range(RESIDENT + 1, 3 * RESIDENT + 2):
        for valid in (1, TILE - 1, TILE):
            n = (tiles - 1) * TILE + valid
            logical = [(i, min(TILE, n - i * TILE)) for i in range(tiles)]
            first = full if assisted and n >= full * TILE else RESIDENT
            slots = [None] * full
            # Replay the summary writes, then read the first output batch.
            slots[:first] = logical[:first]
            for start in range(first, tiles, BANK):
                tail = logical[start:start + BANK]
                slots[RESIDENT:RESIDENT + len(tail)] = tail
            assert slots[:RESIDENT] == logical[:RESIDENT]
            if first == tiles:
                assert slots == logical
                continue

            # The last output batch uses the tail in place. A write to a
            # previous output batch must never invalidate those slots.
            for start in range(RESIDENT, tiles, RESIDENT):
                span = min(n - start * TILE, RESIDENT * TILE)
                last = start * TILE + span == n
                fresh = (span - 1) // (BANK * TILE) * BANK if last else RESIDENT
                offset = RESIDENT - fresh
                slots[offset:RESIDENT] = logical[start:start + fresh]
                count = (span + TILE - 1) // TILE
                assert slots[offset:offset + count] == logical[start:start + count]
