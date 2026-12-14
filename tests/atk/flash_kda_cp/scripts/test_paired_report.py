# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
from decimal import Decimal
import json
import pytest

from paired_report import hot_median, report


def make_fixture(root):
    for rank in range(2):
        folder = root / f"profile{rank}/PROF_trial/mindstudio_profiler_output"
        folder.mkdir(parents=True)
        stamps = [0, 1, 2, 3, 8, 9, 10, 11, 13, 14, 15, 16, 19 + rank, 21, 22, 23, 31 + rank, 33, 34, 35, 36]
        events = [dict(name="AscendCL@aclrtSynchronizeDeviceWithTimeout", pid=1, tid=1, ph="X", ts=t, dur=0.1)
                  for t in stamps]
        (folder / "msprof_sync.json").write_text(json.dumps(events, separators=(",", ":")))
        (root / f"rank{rank}").write_text(f"validated {rank}\n")
        with (root / f"records-{rank}.jsonl").open("w") as handle:
            for i, order in enumerate((["base", "fused"], ["fused", "base"])):
                row = dict(rank=rank, suite="main", gate="G0", index=0, scan=True, iteration=i,
                           order=order, stable=True, finite=True, inputs="same", outputs=dict(base="x", fused="y"),
                           abs_max=0.0)
                print(json.dumps(row), file=handle)


def test_host_report(tmp_path):
    make_fixture(tmp_path)
    row, = report(tmp_path, 2, host_only=True)
    assert (row["base_first"], row["fused_first"]) == (5, 2)
    assert (row["base_us"], row["fused_us"]) == (9, 4)
    assert row["reached_2x"] and "fused_device_us" not in row
    with pytest.raises(ValueError):
        report(tmp_path, 2)


@pytest.mark.parametrize("change", ["missing", "unstable", "tid", "fence", "order"])
def test_incomplete(tmp_path, change):
    make_fixture(tmp_path)
    records = tmp_path / "records-1.jsonl"
    trace = tmp_path / "profile1/PROF_trial/mindstudio_profiler_output/msprof_sync.json"
    if change == "missing":
        (tmp_path / "rank1").write_text("validated 11\n")
    elif change in ("tid", "fence"):
        trace.write_text(trace.read_text().replace('"tid":1' if change == "tid" else '"ph":"X"',
                                                   '"tid":2' if change == "tid" else '"ph":"i"', 1))
    else:
        records.write_text(records.read_text().replace('"x"' if change == "unstable" else '["base", "fused"]',
                                                       '"z"' if change == "unstable" else '["fused", "base"]', 1))
    with pytest.raises(ValueError):
        report(tmp_path, 2, host_only=True)


def test_exact_even_round_median():
    batches = [[{"us": 0}, {"us": d}] for d in [99, 0.1, 0.2]]
    assert hot_median(batches, "us") == Decimal("0.15")
    assert hot_median(batches[:2], "us") == Decimal("0.1")


def test_scan_can_change_between_cases_only(tmp_path):
    from paired_report import rows

    make_fixture(tmp_path)
    for rank in range(2):
        path = tmp_path / f"records-{rank}.jsonl"
        data = [json.loads(s) for s in path.read_text().splitlines()]
        data[1].update(index=1, scan=2)
        path.write_text("".join(json.dumps(x) + "\n" for x in data))
    assert len(rows(tmp_path, 2, host_only=True)) == 4
    data[1]["scan"] = 1
    path.write_text("".join(json.dumps(x) + "\n" for x in data))
    with pytest.raises(ValueError, match="inconsistent strategy"):
        rows(tmp_path, 2, host_only=True)
