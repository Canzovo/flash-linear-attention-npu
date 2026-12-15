# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import csv
from decimal import Decimal
import json

import pytest

from fused_pipes import FIELDS, collect, join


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
