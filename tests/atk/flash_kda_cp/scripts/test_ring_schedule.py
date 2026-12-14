# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Synthetic timing fixtures for ring lifetimes and causal scan dependencies."""

import pytest

from _kda_cp_plan import build_plan
from schedule import Candidate, Evidence, LinkTiming, Uncalibrated, select


def evaluate(plan, variant, heads, stages, links):
    checks = Evidence(True, True, 192 << 20, (10,) * 5, (10,) * 5, True)
    choice, scores = select(plan, 0, heads, 1, stages, links, {variant: checks}, variant)
    return scores[choice]


@pytest.mark.parametrize("slots, expected", [(2, 23), (3, 16), (4, 16)])
def test_reuse_and_final_drain(slots, expected):
    plan = build_plan((0, 256), (1, 0))
    stages = {("cut_prepare", 128, 1): 0, ("finish", 128, 1): 1}
    links = {(1, 0, 1, 1, "deferred"): LinkTiming(1, 0, 10)}
    # The first two H sends finish at 2 and 4. Two slots force the third
    # send to wait for the first Ack at 12. With three it finishes at 6.
    variant = Candidate("C1", state_slots=slots)
    assert evaluate(plan, variant, 3, stages, links) == expected


def test_cut_replay_can_overlap_ack():
    plan = build_plan((0, 768), range(3))
    stages = {("cut_prepare", 256, 1): 0, ("finish", 256, 1): 20,
              ("finish", 128, 1): 10, ("summary", 128, 1): 10,
              ("apply", 0, 1): 1, ("replay", 128, 1): 10}
    links = {(i, i+1, 1, 1, "deferred"): LinkTiming(1, 1, 2) for i in range(2)}
    assert evaluate(plan, Candidate("C1", 2, state_slots=2), 1, stages, links) == 55


@pytest.mark.parametrize("ack, expected", [(0, 13), (12, 22)])
def test_scan_rounds_and_shift(ack, expected):
    plan = build_plan((0, 512), (3, 2, 0, 1))
    stages = {("scan_prepare_summary", 128, 1): 0, ("scan_prepare", 128, 1): 0,
              ("compose", 0, 1): 3, ("scan_finish", 128, 1): 1}
    links = {(i, j, 2, 1, "deferred"): LinkTiming(2, 1, ack) for i, j in ((3, 2), (2, 0), (3, 0))}
    links.update({(i, j, 1, 1, "deferred"): LinkTiming(1, 1, 0) for i, j in ((3, 2), (2, 0), (0, 1))})
    # The two doubling rounds end at [2,6,6,0] then [4,6,10,0]. Each
    # summary Ack follows its merge. The final shift finishes at 12.
    assert evaluate(plan, Candidate("C3", state_slots=2), 1, stages, links) == expected


def test_summary_waits_for_its_own_slot_across_heads():
    plan = build_plan((0, 384), range(3))
    stages = {("scan_prepare_summary", 128, 1): 0, ("scan_prepare", 128, 1): 0,
              ("compose", 0, 1): 2, ("scan_finish", 128, 1): 0}
    links = {(i, i+1, 1, 1, "deferred"): LinkTiming(0, 0, 0) for i in range(2)}
    links[0, 1, 2, 1, "deferred"] = LinkTiming(1, 0, 7)
    assert evaluate(plan, Candidate("C3", state_slots=4), 2, stages, links) == 20


def test_no_inference_from_blocking_or_missing_links():
    plan = build_plan((0, 256), range(2))
    stages = {("cut_prepare", 128, 1): 0, ("finish", 128, 1): 1}
    for links in ({}, {(0, 1, 1, 1): 125}, {(0, 1, 1, 1, "deferred"): 1}):
        with pytest.raises(Uncalibrated):
            evaluate(plan, Candidate("C1", state_slots=3), 2, stages, links)


def test_invalid_choices():
    for kind, depth in (("C1", 1), ("C3", 5), ("C2", 2), ("C0", 4), ("C1", 2.0)):
        with pytest.raises(ValueError):
            Candidate(kind, state_slots=depth)
    for invalid in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            LinkTiming(0, invalid, 0)


def test_partial_wave_requires_measured_concurrency():
    plan = build_plan((0, 256), (1, 0))
    stages = {(name, 128, w): 1 for name in ("cut_prepare", "finish") for w in (1, 2)}
    variant = Candidate("C1", state_slots=2)
    checks = {variant: Evidence(True, True, 192 << 20, (1,) * 5, (1,) * 5, True)}
    links = {(1, 0, 1, 2, "deferred"): LinkTiming(1, 0, 9)}
    with pytest.raises(Uncalibrated):
        select(plan, 0, 3, 2, stages, links, checks, variant)
    links[1, 0, 1, 1, "deferred"] = LinkTiming(1, 0, 0)
    # The last, short wave cannot discharge an earlier outstanding Ack.
    assert select(plan, 0, 3, 2, stages, links, checks, variant)[1][variant] == 12
