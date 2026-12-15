# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import csv
from decimal import Decimal

import pytest

import scan_device
from fused_pipes import FIELDS


def task(start, duration="43.125"):
    t = {field: "3.25" for field in FIELDS.values()}
    t.update({"Op Name": "KdaCpScan", "Task Type": "MIX_AIC",
              "Task Start Time(us)": str(start), "Task Duration(us)": duration})
    return t


def call(i, rank=0):
    return dict(index=3, rank=rank, iteration=i, scan=2, variant="fused",
                start_us=str(100 * i), end_us=str(100 * i + 85), us=85)


def test_independent_clocks():
    # Two device stamps one ns apart, outside the Host time range. The incomplete
    # baseline must never contribute a task to a fused measurement.
    tasks = [task("1797292306496832.678"), {"Op Name": "ChunkKdaFwdPrepare"},
             task("1797292306496832.677", "41.104")]
    rows = scan_device.scan_tasks(tasks, [call(1), call(0)], 0)
    assert [(r["round"], r["device_us"]) for r in rows] == [(0, Decimal("41.104")), (1, Decimal("43.125"))]


@pytest.mark.parametrize("field,value", [
    ("Op Name", "KdaCpOther"), ("Task Type", "AI_CPU"), ("aiv_vec_time(us)", "0"),
    ("Task Duration(us)", "NaN"), ("Task Start Time(us)", "N/A"),
])
def test_invalid_device_task(field, value):
    with pytest.raises(ValueError):
        scan_device.scan_tasks([{**task(7), field: value}], [call(0)], 0)


@pytest.mark.parametrize("field,value", [
    ("rank", 1), ("variant", "base"), ("scan", 0), ("iteration", 0), ("start_us", "82"), ("us", 84),
])
def test_invalid_call(field, value):
    with pytest.raises(ValueError):
        scan_device.scan_tasks([task(1), task(2)], [call(0), {**call(1), field: value}], 0)


def test_incomplete_or_repeated():
    for tasks in ([], [task(1)], [task(1), task(1)], [task(1), task(2), task(3)]):
        with pytest.raises(ValueError):
            scan_device.scan_tasks(tasks, [call(0), call(1)], 0)


def test_group_requires_every_rank(tmp_path, monkeypatch):
    samples = {(3, i, "fused"): {r: call(i, r) for r in range(2)} for i in range(2)}

    def paired(root, world, host_only):
        assert root == tmp_path and world == 2 and host_only
        return samples

    monkeypatch.setattr(scan_device, "rows", paired)
    for rank in range(2):
        folder = tmp_path / f"profile{rank}/PROF_test/mindstudio_profiler_output"
        folder.mkdir(parents=True)
        path = folder / "op_summary_test.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(task(1)))
            writer.writeheader()
            writer.writerows([task(1), task(2)])
    assert len(scan_device.collect(tmp_path, 2)) == 4
    a, b = [group[1] for group in samples.values()]
    a["iteration"], b["iteration"] = 1, 0
    with pytest.raises(ValueError, match="order across ranks"):
        scan_device.collect(tmp_path, 2)
    path.write_text("Op Name\nChunkKdaFwdPrepare\n")
    with pytest.raises(ValueError, match="rank 1 expected 2 scan tasks, found 0"):
        scan_device.collect(tmp_path, 2)
