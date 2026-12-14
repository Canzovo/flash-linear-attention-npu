# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""All timings here are synthetic unit-test fixtures, never calibration data."""
import pytest

from _kda_cp_plan import build_plan
from schedule import Candidate, Evidence, Uncalibrated, select


def evidence(duration, repeats=5, *, passed=True, tail=True):
    return Evidence(passed, True, 192 << 20, (duration,) * repeats, (100,) * repeats, tail)


def test_admission():
    assert evidence(95).eligible(200 << 20)
    assert not evidence(98).eligible(200 << 20)
    assert evidence(98, 10).eligible(200 << 20)
    assert not evidence(98.1, 10).eligible(200 << 20)
    assert not evidence(30, 10, tail=False).eligible(200 << 20)
    assert not evidence(30, passed=False).eligible(200 << 20)
    assert not evidence(20).eligible(100 << 20)
    assert not evidence(float("nan")).eligible(200 << 20)


def test_scan_critical_path():
    plan = build_plan((0, 400), range(4), hosts_by_pe=(0, 0, 1, 1))
    stages = {(name, 100, 4): 5 for name in ("direct_prepare", "scan_prepare", "scan_prepare_summary")}
    stages.update({(name, 100, 4): 1 for name in ("direct_finish", "scan_finish")})
    stages.update({(name, 0, 4): 1 for name in ("compose", "apply")})
    links = {(i, j, k, 4): k for i in range(4) for j in range(4) for k in (1, 2)}
    direct, tree, doubling = Candidate("C0"), Candidate("C2"), Candidate("C3")
    eligible = {direct: evidence(100), tree: evidence(90), doubling: evidence(90)}
    best, scores = select(plan, 0, 4, 4, stages, links, eligible, direct)
    assert best == direct
    assert scores == {direct: 12, tree: 15, doubling: 13}
    del links[1, 3, 2, 4]
    assert tree not in select(plan, 0, 4, 4, stages, links, eligible, direct)[1]
    with pytest.raises(Uncalibrated):
        select(plan, 0, 5, 4, stages, links, eligible, direct)


def test_fixed_cut_overlap():
    plan = build_plan((0, 768), range(3))
    cut = Candidate("C1", 2)
    direct = Candidate("C0")
    stages = {("direct_prepare", 256, 1): 10, ("direct_finish", 256, 1): 20,
              ("cut_prepare", 256, 1): 10, ("finish", 256, 1): 20,
              ("finish", 128, 1): 10, ("summary", 128, 1): 10,
              ("apply", 0, 1): 1, ("replay", 128, 1): 10}
    links = {(0, 1, 1, 1): 1, (1, 2, 1, 1): 1}
    best, scores = select(plan, 0, 1, 1, stages, links, {cut: evidence(90), direct: evidence(100)}, direct)
    assert best == cut
    assert scores == {direct: 72, cut: 63}
