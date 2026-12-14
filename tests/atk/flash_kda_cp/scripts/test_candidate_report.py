# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
from decimal import Decimal
import json

import pytest

from candidate_report import compare
from matrix import cases
from suite_report import write_csv


def series(folder, hot, count=5, defect=None, *, all_lengths=False):
    folder.mkdir()
    header, records = [], []
    for i, shape in enumerate(cases("main")):
        if shape["cp"] != 2 or (not all_lengths and shape["tokens"] != 8192):
            continue
        if defect == "partial" and header:
            continue
        head = dict(index=i, world=2, heads=shape["heads"], tokens=shape["tokens"], layout=shape["layout"],
                    rounds=count, base_first=310, fused_first=210, base_us=200, fused_us=hot)
        header.append(head)
        for j in range(count + 1):
            for rank in range(2):
                for variant in ("base", "fused"):
                    t = head[variant + ("_us" if j else "_first")]
                    if j == count and variant == "fused" and defect == "tail":
                        t = 130
                    records.append(dict(
                        index=i, suite="main", gate="G0", scan=2 if defect == "strategy" else 1,
                        heads=shape["heads"], tokens=shape["tokens"], layout=shape["layout"], rank=rank,
                        iteration=j, variant=variant, start_us=100, end_us=t + 100, us=t,
                        inputs="new" if defect == "input" else "same",
                        outputs=dict(base="other" if defect == "base" else "base",
                                     fused="other" if defect == "output" else "original"),
                        finite=True, stable=True, abs_max=0))
    write_csv(folder / "host_paired.csv", header, list(header[0]))
    with (folder / "host_intervals.jsonl").open("w") as f:
        for row in records:
            print(json.dumps(row), file=f)
    if defect != "missing":
        device = [dict(h, base_device_us=180, fused_device_us=hot - 10) for h in header]
        write_csv(folder / "paired.csv", device, list(device[0]))


@pytest.mark.parametrize("count,hot,defect,passed", [
    (5, 95, None, True), (5, 96, None, False), (10, 98, None, True),
    (10, 99, None, False), (5, 94, "tail", False), (5, 96, "output", False)])
def test_compare(tmp_path, count, hot, defect, passed):
    series(tmp_path / "a", 100, count)
    series(tmp_path / "b", hot, count, defect)
    rows = compare(tmp_path / "a", tmp_path / "b", "main", 2, 8192)
    assert len(rows) == 6
    for row in rows:
        assert row["timing_screen"] is passed
        assert row["host_reduction_pct"] == Decimal(100 - hot)
        assert row["paired_records"] == 2 * (count + 1)
        assert row["changed_fused_outputs"] == (row["paired_records"] if defect == "output" else 0)


@pytest.mark.parametrize("defect", ["partial", "input", "base", "missing", "strategy", "rounds"])
def test_reject_incompatible_measurements(tmp_path, defect):
    series(tmp_path / "a", 100)
    series(tmp_path / "b", 95, 10 if defect == "rounds" else 5, defect)
    with pytest.raises(ValueError):
        compare(tmp_path / "a", tmp_path / "b", "main", 2, 8192)


def test_explicit_host_only_comparison(tmp_path):
    series(tmp_path / "a", 100)
    series(tmp_path / "b", 95, defect="missing")
    rows = compare([tmp_path / "a"], [tmp_path / "b"], "main", 2, 8192, allow_host_only=True)
    for row in rows:
        assert row["candidate_task_trace"] == "incomplete"
        assert row["candidate_fused_device_us"] == row["device_reduction_pct"] == ""
        assert row["host_reduction_pct"] == 5


def test_disjoint_measurements(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        compare([tmp_path / "a"], [tmp_path / "b", tmp_path / "a"], "extended", 128, 8192)


def test_complete_length_matrix(tmp_path):
    series(tmp_path / "a", 100, all_lengths=True)
    series(tmp_path / "b", 90, all_lengths=True)
    series(tmp_path / "c", 90)
    rows = compare(tmp_path / "a", tmp_path / "b", "main", 2, None)
    assert len(rows) == 18
    assert {row["tokens"] for row in rows} == {2048, 4096, 8192}
    assert all(row["timing_screen"] and not row["changed_fused_outputs"] for row in rows)
    with pytest.raises(ValueError, match="incomplete shape set"):
        compare(tmp_path / "a", tmp_path / "c", "main", 2, None)
    with pytest.raises(ValueError, match="unexpected or duplicate shape"):
        compare(tmp_path / "a", tmp_path / "b", "main", 2, 8192)
