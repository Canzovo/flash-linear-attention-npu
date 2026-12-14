# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Replay the device message schedule with a noncommutative list monoid."""
import pytest

from _kda_cp_plan import build_plan
from scan_links import LEVELS, LOCAL_LEVELS, fixed_cuts, tree_links


def replay(plan, owner=15, levels=LOCAL_LEVELS):
    rows = {}
    for rank, part in enumerate(plan.partitions):
        table = tree_links(plan, rank, owner, levels=levels)
        width = 2 * LEVELS + 3
        assert len(table) == len(part.segments) * width
        for i, seg in enumerate(part.segments):
            rows[seg.seq, plan.rank_to_pe[rank]] = table[i*width:(i+1)*width]
    used = set()
    for seq, chain in enumerate(plan.chains):
        pes = [plan.rank_to_pe[seg.rank] for seg in chain]
        links = {pe: rows[seq, pe] for pe in pes}
        full = {p: [p] for p in pes}
        saved = {}
        for d in range(LEVELS):
            last = full.copy()
            for p, row in links.items():
                left, right = row[d], row[LEVELS+d]
                if left >= 0:
                    assert links[left][LEVELS+d] == p
                    assert ("up", p, d) not in used
                    used.add(("up", p, d))
                    if d < levels and not (owner >> d) & 1:
                        saved[p, d] = last[p]
                        full[p] = last[p] + last[left]
                    else:
                        saved[p, d] = last[left]
                        full[p] = last[left] + last[p]
                if right >= 0:
                    assert links[right][d] == p
        entries = {}
        for p, row in links.items():
            root, previous, following = row[-3:]
            if root:
                if previous >= 0:
                    assert links[previous][-1] == p
                    assert ("shift", p) not in used
                    used.add(("shift", p))
                if following >= 0:
                    assert links[following][-2] == p
                entries[p] = full[previous] if previous >= 0 else []
        for d in reversed(range(levels)):
            for p, row in links.items():
                child = row[d]
                if child >= 0:
                    assert child not in entries
                    assert ("down", child, d) not in used
                    used.add(("down", child, d))
                    if (owner >> d) & 1:
                        entries[child] = entries[p]
                        entries[p] = entries[p] + saved[p, d]
                    else:
                        entries[child] = entries[p] + saved[p, d]
        assert [entries[p] for p in pes] == [pes[:i] for i in range(len(pes))]


def test_tree_peers():
    for size in range(2, 129):
        n = size * 100
        for ranks in (tuple(range(size)), tuple(reversed(range(size)))):
            hosts = tuple(pe // 16 for pe in range(size))
            for edges in ((0, n), (0, n//16, 3*n//16, 13*n//16, n), (0, 1, 100, 101, n-1, n)):
                replay(build_plan(edges, ranks, hosts_by_pe=hosts))


def test_fragmented_hosts():
    replay(build_plan((0, 300, 700), (0, 2, 1, 3, 4, 6, 5), hosts_by_pe=(0, 0, 1, 1, 0, 1, 0)))
    with pytest.raises(ValueError):
        tree_links(build_plan((0, 180), range(9), hosts_by_pe=tuple(i % 2 for i in range(9))), 0)
    with pytest.raises(ValueError):
        tree_links(build_plan((0, 170), range(17), hosts_by_pe=(0,) * 17), 0)
    with pytest.raises(ValueError):
        tree_links(build_plan((0, 200), range(2), layout="zigzag"), 0)


def test_fixed_positions():
    for n in (1, 63, 64, 65, 127, 128, 129, 2048, 4096, 8192, 16384):
        plan = build_plan((0, 4*n), range(4))
        assert fixed_cuts(plan, 0, 3) == fixed_cuts(plan, 3, 3) == [0]
        segment, = plan.partitions[1].segments
        assert sorted({fixed_cuts(plan, 1, i)[0] for i in range(4)}) == list(segment.cuts())
        assert max(segment.cuts()) * 64 < n
        assert fixed_cuts(plan, 1, 4) == [segment.chunks]
        assert fixed_cuts(plan, 0, 4) == fixed_cuts(plan, 3, 4) == [0]
    for invalid in (-1, 5):
        with pytest.raises(ValueError):
            fixed_cuts(plan, 1, invalid)


def test_cut_turn():
    plan = build_plan((0, 4*512), (3, 2, 1, 0), layout="zigzag")
    assert fixed_cuts(plan, 0, 3) == [0, 0]
    assert fixed_cuts(plan, 3, 3) == [3, 3]
    assert fixed_cuts(plan, 3, 4) == [4, 4]
    # A packed reset at the turn breaks the physical self-edge.
    plan = build_plan((0, 1024, 2048), (3, 2, 1, 0), layout="zigzag")
    assert fixed_cuts(plan, 3, 3) == [0, 0]
    assert fixed_cuts(plan, 3, 4) == [0, 0]


@pytest.mark.parametrize("owner", range(16))
def test_tree_owners(owner):
    for size in (*range(2, 19), 31, 32, 63, 64, 126, 128):
        n = size * 100
        hosts = tuple(pe // 16 for pe in range(size))
        for ranks in (tuple(range(size)), tuple(reversed(range(size)))):
            plan = build_plan((0, n), ranks, hosts_by_pe=hosts)
            replay(plan, owner)
            # On a full run a worker's four choices identify its sole root.
            if size % 16 == 0:
                for first in range(0, size, 16):
                    roots = [i for i in range(16) if tree_links(plan, first + i, owner)[-3]]
                    assert roots == [owner]
            replay(build_plan((0, 37, n//2+1, n-43, n), ranks, hosts_by_pe=hosts), owner)
    replay(build_plan((0, 300, 700), (0, 2, 1, 3, 4, 6, 5), hosts_by_pe=(0, 0, 1, 1, 0, 1, 0)), owner)


@pytest.mark.parametrize("owner", [-1, 16, True, 2.5])
def test_reject_bad_owner(owner):
    with pytest.raises(ValueError):
        tree_links(build_plan((0, 200), range(2)), 0, owner)


@pytest.mark.parametrize("levels", [1, 2, 3, 4])
def test_subtree_order(levels):
    for size in range(2, 129):
        hosts = tuple(i // 16 for i in range(size))
        ranks = tuple(reversed(range(size)))
        length = size * 193
        edges = (0, length // 16, 3 * length // 16, 13 * length // 16, length)
        replay(build_plan(edges, ranks, hosts_by_pe=hosts), levels=levels)
        plan = build_plan((0, length), ranks, hosts_by_pe=hosts)
        replay(plan, levels=levels)
        if levels == LOCAL_LEVELS:
            for rank in range(size):
                assert tree_links(plan, rank) == tree_links(plan, rank, levels=levels)
    for owner in range(1 << levels):
        plan = build_plan((0, 1, 4431, 5878, 67 * 137), range(67), hosts_by_pe=tuple(i // 16 for i in range(67)))
        replay(plan, owner, levels)


@pytest.mark.parametrize("value", [-1, 0, True, 1.1, 5])
def test_invalid_depth(value):
    with pytest.raises(ValueError, match="depth"):
        tree_links(build_plan((0, 200), range(2)), 0, levels=value)


def test_reject_uneven_rank_sizes_before_tree():
    with pytest.raises(ValueError, match="same positive token count"):
        build_plan((0, 1, 4431, 5878, 9121), range(67), hosts_by_pe=tuple(i // 16 for i in range(67)))
