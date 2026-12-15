# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""One-host hardware-independent checks for global C1 decisions."""
import csv
from pathlib import Path

import pytest

from _kda_cp_plan import build_plan
from direct_policy import DirectPolicy
from direct_wave import pair_eligible
from suite_report import strategy


def make_policy(tmp_path, single=2, pair=3, delay=1):
    p = tmp_path / "fit.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("excluded_hv k setup segment prepare finish unassisted delay".split())
        for k, prep in [(1, single), (2, pair)]:
            for h in (32, 64, 96):
                w.writerow([h, k, 0, 0, prep, 1, 0, delay * k])
    return DirectPolicy(p)


def test_complete_segments_can_reuse_capacity_across_sequences(tmp_path):
    policy = make_policy(tmp_path)
    # The two local segments on each rank each need at most 80 tiles.
    edges = (0, 3072, 13312, 16384)
    plan = build_plan(edges, (1, 0), hosts_by_pe=(0, 0))
    assert pair_eligible(plan)
    assert policy.choose(plan, 32).paired
    assert not pair_eligible(build_plan((0, 2944, 13312, 16384), (1, 0)))
    assert not pair_eligible(build_plan((0, 3072, 13311, 16384), (1, 0)))


def test_uniform_link_costs_ignore_physical_rank_permutation(tmp_path):
    policy = make_policy(tmp_path)
    edges = (0, 256, 768, 3328, 4096)
    plans = [build_plan(edges, mapping, hosts_by_pe=(0,) * 4)
             for mapping in [(0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2)]]
    decisions = [policy.choose(plan, 64) for plan in plans]
    assert len(set(decisions)) == 1
    assert decisions[0].local_first


def test_close_predictions_keep_default(tmp_path):
    policy = make_policy(tmp_path, single=20, pair=40)
    plan = build_plan((0, 1024), (0, 1), hosts_by_pe=(0, 0))
    assert policy.choose(plan, 32) == next(policy.options(plan, 32))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1])
def test_costs_must_be_measured_and_positive(tmp_path, bad):
    with pytest.raises(ValueError):
        make_policy(tmp_path, delay=bad)


def test_unknown_topology_and_zigzag_are_not_calibrated(tmp_path):
    policy = make_policy(tmp_path)
    for plan in (build_plan((0, 1024), (0, 1)),
                 build_plan((0, 1024), (0, 1), layout="zigzag", hosts_by_pe=(0, 0))):
        with pytest.raises(ValueError):
            policy.choose(plan, 32)


def test_report_preserves_both_direct_choices():
    row = dict(scan=3, cut=0, send_first=True, pair_heads=True, local_first=True)
    assert strategy(row) == "C1-0/4-send-first-local-first-paired"
    for invalid in (dict(pair_heads=1), dict(scan=1), dict(cut=2), dict(send_first=False)):
        with pytest.raises(ValueError):
            strategy({**row, **invalid})



@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown", "alias"])
def test_calibration_folds_are_complete(tmp_path, change):
    make_policy(tmp_path)
    f = tmp_path / "fit.csv"
    rows = f.read_text().splitlines()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[1])
    elif change == "unknown":
        rows.append(rows[1].replace("32,1,", "32,3,"))
    else:
        rows[2] = rows[1].replace("32,", "032,")
    f.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="folds"):
        DirectPolicy(f)


def test_frozen_table_matches_median_of_folds():
    policy = DirectPolicy(Path(__file__).with_name("calibration") / "a3_direct.csv")
    assert policy.costs[1][0].prepare == pytest.approx(4.886830265591879)
    assert policy.costs[2][0].finish == pytest.approx(3.3771491964843805)
