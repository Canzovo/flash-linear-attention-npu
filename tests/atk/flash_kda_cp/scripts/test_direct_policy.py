# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""One-host hardware-independent checks for global C1 decisions."""
import csv
from pathlib import Path

import pytest

from _kda_cp_plan import build_plan
from direct_policy import DirectChoice, DirectPolicy, ScanComparison
from direct_wave import StreamCost, WaveCost, pair_eligible, project
from schedule import project_scan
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


@pytest.mark.parametrize("tokens", [1, 63, 64])
def test_stream_first_receive_overlaps_prepare(tokens):
    plan = build_plan((0, 2 * tokens), (1, 0), hosts_by_pe=(0, 0))
    timing = project(plan, 32, WaveCost(0, 0, 1, 1, 0), {(1, 0): 1}, stream=StreamCost(0, 3, 0, 2))
    # Both ranks prepare until 3. Rank zero finishes at 5, then hands
    # off at 6, 9, 12 and 15. The receiver needs two more units.
    assert timing.first_wait_us == (0, 3)
    assert timing.wait_us == (0, 6)
    assert timing.end_us == (15, 17)


def test_four_slot_reuse_preserves_both_rank_orders():
    costs = WaveCost(0, 0, 1, 1, 0)
    for ranks in ((0, 1), (1, 0)):
        plan = build_plan((0, 32768), ranks, hosts_by_pe=(0, 0))
        timing = project(plan, 32, costs, {ranks: 1}, stream=StreamCost(0, 3, 0, 2))
        # Four 64-block windows per wave. The first producer takes 192,
        # then the consumer runs for 512 per wave, plus one per handoff.
        assert timing.end_us == (2244, 2756)
        assert timing.first_wait_us == (0, 513)
        assert timing.slow_rank == 1


def test_stream_calibration_can_be_omitted():
    parent = Path(__file__).with_name("calibration")
    old = DirectPolicy(parent / "a3_direct.csv")
    new = DirectPolicy(parent / "a3_direct.csv", parent / "a3_stream.csv")
    assert new.stream == StreamCost(34.75, 4.940625, 2.0, 3.3421875)
    for n in (4096, 4097, 16384):
        plan = build_plan((0, 2 * n), (1, 0), hosts_by_pe=(0, 0))
        original = old.choose(plan, 32)
        selected = new.choose(plan, 32)
        assert not original.stream
        if n < 16384:
            assert selected == original
        else:
            assert selected.stream and not selected.paired and not selected.local_first
            assert selected.end_us <= 0.95 * original.end_us


@pytest.mark.parametrize("key,bad", [
    ("delay", 1), ("setup", 2), ("excluded_hv", 64), ("prepare_block", 0),
    ("finish_block", float("nan")), ("prepare_setup", -1), ("finish_setup", float("inf")),
])
def test_invalid_producer_calibration(tmp_path, key, bad):
    make_policy(tmp_path)
    table = tmp_path / "stream.csv"
    with table.open("w", newline="") as f:
        rows = [dict(excluded_hv=h, delay=2, setup=0, prepare_setup=2, prepare_block=3,
                     finish_setup=0, finish_block=1) for h in (32, 64, 96)]
        rows[0][key] = bad
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        DirectPolicy(tmp_path / "fit.csv", table)


def test_stream_strategy_is_exclusive():
    row = dict(scan=3, cut=0, send_first=True, stream_heads=True)
    assert strategy(row) == "C1-0/4-send-first-stream"
    for change in (dict(pair_heads=True), dict(local_first=True), dict(cut=1), dict(scan=2),
                   dict(stream_heads=1), dict(send_first=False)):
        with pytest.raises(ValueError):
            strategy({**row, **change})


@pytest.mark.parametrize("heads", [32, 64, 96])
@pytest.mark.parametrize("cp", [2, 4, 8])
def test_column_choice_is_global_and_preserves_unaligned_segments(cp, heads):
    parent = Path(__file__).with_name("calibration")
    previous = DirectPolicy(parent / "a3_direct.csv", parent / "a3_stream.csv")
    current = DirectPolicy(parent / "a3_direct.csv", parent / "a3_stream.csv", parent / "a3_columns.csv")
    for tokens in (2048, 3072, 4096, 5120, 5248, 8192, 10240, 10368, 16384):
        for edges in ((0, tokens * cp), (0, 37, cp * tokens - 43, cp * tokens)):
            decisions = []
            for ranks in (range(cp), reversed(range(cp))):
                plan = build_plan(edges, tuple(ranks), hosts_by_pe=(0,) * cp)
                old = previous.choose(plan, heads)
                new = current.choose(plan, heads)
                decisions.append(new)
                if new.columns:
                    assert len(edges) == 2
                    assert not (new.paired or new.stream or new.local_first)
                    assert new.end_us * current.column_margin <= 0.95 * old.end_us
                else:
                    assert new == old
            assert decisions[0] == decisions[1]


@pytest.mark.parametrize("field,bad", [
    ("setup", 0), ("delay", -1), ("excluded_hv", 64), ("capacity", 0),
    ("overrun_p90", 0.99), ("overrun_p90", float("nan")), ("window", -1), ("window", float("nan")), ("prepare", 0), ("finish", float("inf")),
])
def test_invalid_column_calibration(tmp_path, field, bad):
    parent = Path(__file__).with_name("calibration")
    with (parent / "a3_columns.csv").open() as f:
        rows = list(csv.DictReader(f))
    table = tmp_path / "columns.csv"
    rows[0][field] = bad
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        DirectPolicy(parent / "a3_direct.csv", parent / "a3_stream.csv", table)
    with pytest.raises(ValueError):
        DirectPolicy(parent / "a3_direct.csv", None, parent / "a3_columns.csv")


def test_column_strategy_is_exclusive():
    row = dict(scan=3, cut=0, send_first=True, column_heads=True)
    assert strategy(row) == "C1-0/4-send-first-columns"
    for change in (dict(pair_heads=True), dict(stream_heads=True), dict(local_first=True), dict(cut=1),
                   dict(scan=2), dict(column_heads=1), dict(send_first=False)):
        with pytest.raises(ValueError):
            strategy({**row, **change})


@pytest.mark.parametrize("cp", [2, 4, 8, 16])
@pytest.mark.parametrize("heads", [32, 64, 96])
@pytest.mark.parametrize("table", ["a3_scan.csv", "a3_scan_e4a.csv"])
def test_one_host_scan_routing(cp, heads, table):
    parent = Path(__file__).with_name("calibration")
    compare = ScanComparison(parent / table)
    policy = DirectPolicy(parent / "a3_direct.csv", parent / "a3_stream.csv", parent / "a3_columns.csv")
    for n in (2048, 4096, 8192, 16384):
        total = n * cp
        for edges in ((0, total), (0, total // 16, 3 * total // 16, 13 * total // 16, total)):
            decisions = []
            for mapping in (range(cp), reversed(range(cp))):
                plan = build_plan(edges, tuple(mapping), hosts_by_pe=(0,) * cp)
                choice = policy.choose(plan, heads)
                decisions.append(compare.use_scan(plan, heads, choice))
            assert decisions[0] == decisions[1]
            if cp == 8 and heads == 32:
                assert decisions[0] == (len(edges) == 2)


@pytest.mark.parametrize("table", ["a3_scan.csv", "a3_scan_e4a.csv"])
def test_scan_margin_is_global_and_requires_one_host(table):
    compare = ScanComparison(Path(__file__).with_name("calibration") / table)
    plan = build_plan((0, 8192), (0, 1), hosts_by_pe=(0, 0))
    slowest = max(project_scan(plan, 64, "C3", compare.cost, compare))
    assert not compare.use_scan(plan, 64, DirectChoice(False, False, slowest / 0.96))
    assert compare.use_scan(plan, 64, DirectChoice(False, False, slowest / 0.94))
    remote = build_plan((0, 8192), (0, 1), hosts_by_pe=(0, 1))
    with pytest.raises(ValueError):
        compare.use_scan(remote, 64, DirectChoice(False, False, slowest))
    with pytest.raises(ValueError):
        compare.get((0, 1, 3, 16, "family_C3"))


@pytest.mark.parametrize("field,bad", [("excluded_hv", 64), ("summary", -1), ("merge", "inf"), ("latency", "nan")])
def test_invalid_scan_calibration(tmp_path, field, bad):
    with (Path(__file__).with_name("calibration") / "a3_scan.csv").open() as f:
        rows = list(csv.DictReader(f))
    rows[0][field] = bad
    path = tmp_path / "scan.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        ScanComparison(path)


def test_stream_segment_cost_only_on_descriptor_change():
    cost = WaveCost(0, 5, 1, 1, 0)
    stream = StreamCost(0, 1, 0, 4)

    def elapsed(edges, helpers):
        plan = build_plan(edges, (1, 0), hosts_by_pe=(0, 0))
        return project(plan, 32, cost, {}, stream=stream, helpers=helpers).end_us

    # Same total length. Each rank either has a single two-window
    # sequence or two independent sequences and one restart per wave.
    whole = (0, 8192, 16384)
    split = (0, 4096, 8192, 12288, 16384)
    assert elapsed(whole, 8) == elapsed(whole, 4)
    assert elapsed(split, 8) == tuple(x + 4 * cost.segment for x in elapsed(split, 4))


def test_paired_prices_only_additional_helper_tiles():
    cost = WaveCost(0, 0, 12, 1, 0)

    def elapsed(n, helpers):
        plan = build_plan((0, n, 2*n), (0, 1), hosts_by_pe=(0, 0))
        return project(plan, 32, cost, {}, paired=True, helpers=helpers).end_us

    assert elapsed(512, 4) == elapsed(512, 8)
    # 64 tiles: 16 covered by the calibration vs. 22 by the 8-helper
    # split. The paired prepare rate covers two 48-tile foregrounds.
    assert elapsed(4096, 8) == tuple(x - 6 * (64 * 12 / 96) for x in elapsed(4096, 4))
    with pytest.raises(ValueError):
        elapsed(4096, 6)


@pytest.mark.parametrize("cp,heads,tokens,packed,winner", [
    (2, 32, 4096, False, "paired"),
    (4, 64, 4096, False, "paired"),
    (4, 96, 4096, False, "paired"),
    (8, 64, 4096, True, "paired"),
    (4, 96, 8192, True, "local"),
    (4, 64, 2048, True, "paired_local"),
    (4, 64, 4096, True, "paired_local"),
    (2, 64, 8192, False, "columns"),
    (2, 96, 8192, False, "columns"),
    (4, 96, 8192, False, "columns"),
    (8, 32, 2048, True, "columns"),
    (8, 96, 2048, False, "columns"),
    (16, 64, 4096, True, "scan"),
    (16, 64, 8192, True, "scan"),
])
def test_dynamic_g0_paired_measurements(cp, heads, tokens, packed, winner):
    parent = Path(__file__).with_name("calibration")
    policy = DirectPolicy(parent / "a3_direct.csv", parent / "a3_stream.csv", parent / "a3_columns.csv")
    scan = ScanComparison(parent / "a3_scan_e4a.csv")
    total = cp * tokens
    edges = (0, total // 16, 3 * total // 16, 13 * total // 16, total) if packed else (0, total)
    for ranks in (range(cp), reversed(range(cp))):
        plan = build_plan(edges, tuple(ranks), hosts_by_pe=(0,) * cp)
        choice = policy.choose(plan, heads, dynamic=True)
        if scan.use_scan(plan, heads, choice, dynamic=True):
            assert winner == "scan"
        else:
            flags = ("paired", "local_first", "stream", "columns")
            active = [flag.split("_")[0] for flag in flags if getattr(choice, flag)]
            assert "_".join(active) == winner
