# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""The fixtures are synthetic, not A3 calibration data."""
import pytest

from _kda_cp_plan import build_plan
from schedule import LinkTiming, ScanCost, Uncalibrated, project_scan


COST = ScanCost(setup=7, segment=1, prepare=2, summary=3, bank=4, finish=5, compose=7, apply=3)


def test_doubling_shift_releases_each_sender_after_ack():
    plan = build_plan((0, 128), [1, 0], hosts_by_pe=[0, 0])
    link = {(1, 0, 1, 16, "family_C3"): LinkTiming(1, 2, 4)}
    # Without setup, first wave ends at (18,14). The second wave
    # begins with different per-rank clocks and ends at (36,32).
    assert project_scan(plan, 32, "C3", COST, link) == (43, 39)


def test_tree_uses_both_directions_and_both_leaves():
    plan = build_plan((0, 128), [1, 0], hosts_by_pe=[0, 0])
    link = {(1, 0, 2, 16, "family_C2"): 2, (0, 1, 1, 16, "family_C2"): 1}
    # Each leaf pays 6 per wave before the upsweep. Only the right
    # leaf applies the left summary after the parent entry arrives.
    assert project_scan(plan, 32, "C2", COST, link) == (52, 55)
    del link[0, 1, 1, 16, "family_C2"]
    with pytest.raises(Uncalibrated):
        project_scan(plan, 32, "C2", COST, link)


@pytest.mark.parametrize("kind", ["C2", "C3"])
def test_independent_packed_sequences_do_not_carry_the_other_rank_clock(kind):
    plan = build_plan((0, 63, 128, 256), [0, 1])
    # Rank zero has three chunks in two segments. Rank one has two in
    # one segment. No sequence crosses rank boundaries.
    assert project_scan(plan, 32, kind, COST, {}) == (53, 37)


def test_last_head_has_no_later_rows_for_evicted_banks():
    plan = build_plan((0, 32768), [0, 1])
    link = {(0, 1, 1, 16, "family_C3"): LinkTiming(0, 0, 0)}
    counts = ScanCost(0, 0, 1, 0, 5, 0, 0, 0)
    # First wave saves two banks, second wave none. The helper handles
    # 48 tiles in each. Both ranks must wait for the real shift.
    assert project_scan(plan, 32, "C3", counts, link) == (554, 554)


def test_invalid_costs_and_unsupported_scan():
    plan = build_plan((0, 128), [0, 1])
    for invalid in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            ScanCost(0, 0, 1, 1, invalid, 0, 0, 0)
    with pytest.raises(ValueError):
        project_scan(plan, 32, "C1", COST, {})
    with pytest.raises(ValueError):
        project_scan(build_plan((0, 128), [0, 1], layout="zigzag"), 32, "C3", COST, {})
