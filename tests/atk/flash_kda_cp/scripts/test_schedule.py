# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""All timings here are synthetic unit-test fixtures, never calibration data."""
import pytest

from _kda_cp_plan import build_plan
from schedule import Candidate, Evidence, Uncalibrated, prepare_front, prepare_suffix, select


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


@pytest.mark.parametrize("n, suffix", [(127, 0), (512, 128), (639, 0), (640, 128), (2048, 512),
                                     (4096, 1024), (8192, 2048), (8193, 0), (16384, 0)])
def test_prepare_split(n, suffix):
    assert prepare_suffix(n, 1) == suffix
    assert not prepare_suffix(n, 2)
    if suffix:
        assert suffix % 128 == (n - suffix) % 128 == 0
        assert 0 <= n - 4 * suffix < 512
        front = prepare_front(n, 1)
        assert 0 <= n - 8 * front < 1024
        assert front % 128 == 0 and front + suffix < n
    assert prepare_front(n, 2) == 0
    if n > 4096:
        assert not prepare_suffix(n, 1, 64)


def test_helper_constraints():
    for args in [("C0", 16, 4), ("C2", 15, 4), ("C3", 20, 4), ("C3", 16, 1), ("C3", 21, 0)]:
        with pytest.raises(ValueError):
            Candidate(args[0], workers=args[1], helpers=args[2])
    with pytest.raises(ValueError):
        prepare_suffix(2048, 1, 96)


def test_cooperative_prepare_calibration():
    plan = build_plan((0, 4096), range(2))
    plain = Candidate("C3", workers=16)
    split = Candidate("C3", workers=16, helpers=4)
    checks = {plain: evidence(100), split: evidence(90)}
    links = {(0, 1, 1, 16): 1}
    stages = {("scan_prepare_summary", 2048, 16): 10, ("scan_prepare", 2048, 16): 6,
              ("scan_finish", 2048, 16): 4}
    args = (stages, links, checks, plain)
    assert select(plan, 0, 32, 20, *args) == (plain, {plain: 30})
    stages.update({("assisted_scan_prepare_summary", 2048, 16): 8,
                   ("assisted_scan_prepare", 2048, 16): 5})
    assert select(plan, 0, 32, 20, *args) == (plain, {plain: 30})
    stages.update({("pipelined_scan_prepare_summary", 2048, 16): 7,
                   ("pipelined_scan_prepare", 2048, 16): 4})
    assert select(plan, 0, 32, 20, *args) == (split, {plain: 30, split: 25})
    assert select(plan, 0, 32, 19, *args) == (plain, {plain: 30})
    # Last wave has only one head. Require a separate calibration for it.
    with pytest.raises(Uncalibrated):
        select(plan, 0, 33, 20, *args)
    checks[split] = evidence(90, passed=False)
    assert select(plan, 0, 32, 20, *args) == (plain, {plain: 30})


def test_partial_partition_only_offloads_unbroken_rank():
    plan = build_plan((0, 1024, 4096), (0, 1))
    split = Candidate("C3", workers=16, helpers=4)
    stages = {("scan_prepare_summary", 1024, 16): 12, ("assisted_scan_prepare", 2048, 16): 6,
              ("scan_finish", 1024, 16): 2, ("scan_finish", 2048, 16): 4}
    links = {(0, 1, 1, 16): 1}
    checks = {split: evidence(100)}
    assert select(plan, 1, 16, 20, stages, links, checks, split) == (split, {split: 17})
    with pytest.raises(Uncalibrated):
        select(plan, 0, 16, 20, stages, links, checks, split)


def test_cut_helpers_never_overlap_replayed_prefix():
    plan = build_plan((0, 4096), range(2))
    cut = Candidate("C1", 3, workers=16, helpers=4)
    stages = {("assisted_cut_prepare", 2048, 16): 10, ("finish", 2048, 16): 2}
    links = {(0, 1, 1, 16): 1}
    assert select(plan, 0, 32, 20, stages, links, {cut: evidence(100)}, cut)[0] == cut
    for n in range(128, 8193, 128):
        assert n * 3 // 4 <= n - prepare_suffix(n, 1)
