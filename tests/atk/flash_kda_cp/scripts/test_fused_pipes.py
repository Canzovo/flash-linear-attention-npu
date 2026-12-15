# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import csv
from decimal import Decimal
import json

import pytest

from fused_pipes import FIELDS, collect, collect_scan, join, scan_sequence


def event(start):
    name = "KdaCpScan"
    record = {field: "3.25" for field in FIELDS.values()}
    record.update({"Op Name": name, "Task Type": "MIX_AIC", "Task Duration(us)": "43.125",
                   "Task Start Time(us)": str(start) + "  "})
    call = dict(variant="fused", rank=0, index=3, iteration=1, device_us=43.125,
                us=85.0, first_task_us=str(start), tasks=[[name, 43.125]])
    return record, call


def test_match_by_device_clock():
    # The timestamps have a smaller separation than a binary64 ULP.
    a, first = event("1797292306496832.677")
    b, second = event("1797292306496832.678")
    second["iteration"] = 0
    b["aiv_vec_time(us)"] = "1.012"
    rows = join([{"Op Name": "ChunkKdaFwdPrepare"}, a, b], [second, first], 0)
    assert [r["aiv_vec_time_us"] for r in rows] == [Decimal("1.012"), Decimal("3.25")]
    assert rows[0]["duration_us"] == 85 and rows[0]["device_us"] == Decimal("43.125")


@pytest.mark.parametrize("bad", ["N/A", "0", "-1", "Infinity", "NaN", ""])
def test_bad_pipe(bad):
    task, call = event(7)
    task["aic_mac_time(us)"] = bad
    with pytest.raises(ValueError):
        join([task], [call], 0)


@pytest.mark.parametrize("field,value", [
    ("Task Type", "AI_CPU"), ("Task Start Time(us)", "7.001"), ("Task Duration(us)", "43.1"),
    ("Op Name", "KdaCpOther"),
])
def test_different_task(field, value):
    task, call = event(7)
    task[field] = value
    with pytest.raises(ValueError):
        join([task], [call], 0)


def test_duplicate_or_extra_record():
    task, call = event(7)
    extra, _ = event(8)
    for tasks, calls in (([task, task], [call]), ([task], [call, call]), ([task, extra], [call]),
                         ([task], [dict(call, tasks=call["tasks"] * 2)]), ([], [])):
        with pytest.raises(ValueError):
            join(tasks, calls, 0)


def test_two_ranks(tmp_path):
    records = []
    for rank in range(2):
        task, call = event(7 + rank)
        folder = tmp_path / f"profile{rank}/PROF_test/mindstudio_profiler_output"
        folder.mkdir(parents=True)
        with (folder / "op_summary_test.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(task))
            writer.writeheader()
            writer.writerow(task)
        records.extend([{"variant": "base", "rank": rank}, dict(call, rank=rank)])
    path = tmp_path / "intervals.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    assert [r["rank"] for r in collect(tmp_path, 2)] == [0, 1]
    records[-1]["index"] += 1
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="rank coverage"):
        collect(tmp_path, 2)


def test_scan_launch_order():
    a, _ = event("1797292306496832.677")
    b, _ = event("1797292306496832.678")
    b["Task Duration(us)"] = "41.125"
    windows = [dict(variant=name, rank=0, index=2, round=i, duration_us=70)
               for i, name in enumerate(["fused", "base", "fused"])]
    rows = scan_sequence([b, {"Op Name": "ChunkKdaFwdPrepare"}, a], windows)
    assert [(r["round"], r["device_us"]) for r in rows] == [(0, Decimal("43.125")), (2, Decimal("41.125"))]


@pytest.mark.parametrize("change", [
    {"Task Type": "AI_CPU"}, {"Op Name": "KdaCpOther"}, {"Task Start Time(us)": "1"},
    {"aic_mac_time(us)": "0"}, {"Task Duration(us)": "-1"},
])
def test_invalid_scan(change):
    a, _ = event(1)
    b, _ = event(2)
    b.update(change)
    with pytest.raises(ValueError):
        scan_sequence([a, b], [dict(variant="fused")] * 2)


def test_scan_only_complete_group(tmp_path):
    folders = []
    for rank in range(2):
        folder = tmp_path / f"profile{rank}/PROF_test/mindstudio_profiler_output"
        folder.mkdir(parents=True)
        folders.append(folder)
        events = [dict(name="AscendCL@aclrtSynchronizeDeviceWithTimeout", ph="X", pid=1, tid=2,
                       ts=100*t, dur=1) for t in range(21)]
        (folder / "msprof_test.json").write_text(json.dumps(events, separators=(",", ":")))
        (tmp_path / f"rank{rank}").write_text(f"validated {rank}\n")
        records = [dict(index=1, rank=rank, suite="main", gate="G0", scan=1, finite=True,
                        stable=True, iteration=i, order=order, inputs="input",
                        outputs={"base": "a", "fused": "b"}, abs_max=0) for i, order in enumerate([["base", "fused"], ["fused", "base"]])]
        (tmp_path / f"records-{rank}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        a, _ = event(10)
        b, _ = event(110)
        with (folder / "op_summary_test.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(a))
            writer.writeheader()
            writer.writerows([a, b])
    rows = collect_scan(tmp_path, 2)
    assert [(r["rank"], r["round"]) for r in rows] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(r["duration_us"] == 100 and r["sync_us"] == 1 and r["device_us"] == Decimal("43.125")
               for r in rows)
    rank_log = tmp_path / "records-1.jsonl"
    original = rank_log.read_text()
    rank_log.write_text(original.replace('"input"', '"changed"', 1))
    with pytest.raises(ValueError, match="input changed"):
        collect_scan(tmp_path, 2)
    rank_log.write_text(original)
    path = folders[-1] / "op_summary_test.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        collect_scan(tmp_path, 2)


def test_stream_kernel_name_must_match_the_plan():
    first, _ = event(7)
    second, _ = event(8)
    second["Op Name"] = "KdaCpStream"
    windows = [dict(variant="fused", rank=0, index=i, round=1, duration_us=70) for i in (1, 2)]
    assert len(scan_sequence([first, second], windows, {2})) == 2
    for indices in (set(), {1}, {1, 2}):
        with pytest.raises(ValueError):
            scan_sequence([first, second], windows, indices)


def test_column_tasks_must_match_dispatch():
    task, _ = event(7)
    task["Op Name"] = "KdaCpColumns"
    windows = [dict(variant="fused", rank=0, index=3, round=1, duration_us=70)]
    assert len(scan_sequence([task], windows, column_cases={3})) == 1
    with pytest.raises(ValueError):
        scan_sequence([task], windows, stream_cases={3})
    with pytest.raises(ValueError):
        scan_sequence([task], windows)
    with pytest.raises(ValueError):
        scan_sequence([task], windows, stream_cases={3}, column_cases={3})
