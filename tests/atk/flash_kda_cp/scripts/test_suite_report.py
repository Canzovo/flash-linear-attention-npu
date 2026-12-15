# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import csv
import gzip
import io
import math
import json

import pytest

from matrix import SYNTHETIC_GATES, cases, set_gate
from suite_report import audit_batch, collect, strategy, write_csv


def fixture(directory, defect=None, gate="G0"):
    header = dict(index=0, world=2, heads=32, tokens=2048, layout="dense", rounds=5,
                  base_first=35, fused_first=15, base_us=13, fused_us=6.5)
    data = []
    for j in range(6):
        for name in ("base", "fused"):
            for rank in range(2):
                # Alternate the slow rank. The maximum has to precede the median.
                elapsed = 10 + j if name == "base" else (10 + j) / 2
                if j == 0:
                    elapsed = 35 if name == "base" else 15
                if rank != j % 2:
                    elapsed -= 2
                data.append(dict(index=0, suite="main", gate=gate, scan=3, cut=0, heads=32,
                                 tokens=2048, layout="dense", rank=rank, iteration=j, variant=name,
                                 start_us="100.000", end_us=str(100 + elapsed), us=elapsed, inputs="a",
                                 outputs={"base": "b", "fused": "c"}, finite=True, stable=True, abs_max=0.1))
    if defect == "gate":
        data[-1]["gate"] = "G0"
    elif defect == "rank":
        data.pop()
    elif defect == "duplicate":
        data.append(data[0])
    elif defect == "input":
        data[-1]["inputs"] = "z"
    elif defect == "time":
        data[0]["end_us"] = "100.000"
    elif defect == "median":
        header["base_us"] = 11
    elif defect == "shape":
        data[0]["heads"] = 96
    elif defect == "mode":
        data[0]["cut"] = 1
    elif defect == "order":
        data[0]["send_first"] = True
    elif defect == "device":
        task = dict(header, fused_us=4, base_device_us=9, fused_device_us=4)
        write_csv(directory / "paired.csv", [task], list(task))
    write_csv(directory / "host_paired.csv", [header], list(header))
    (directory / "host_intervals.jsonl").write_text("".join(json.dumps(x) + "\n" for x in data))


def batches(root):
    return list(audit_batch(root, "main", list(cases("main")), csv.writer(io.StringIO())))


def test_doubling_segment_order():
    assert strategy({"scan": 1}) == "C3"
    assert strategy({"scan": 1, "send_first": True}) == "C3-send-first-inout"
    for invalid in ({"scan": 0}, {"scan": 2}, {"scan": 1, "cut": 0}):
        with pytest.raises(ValueError):
            strategy(dict(invalid, send_first=True))


def test_max_rank_then_median(tmp_path):
    fixture(tmp_path)
    row, = batches(tmp_path)
    assert row["speedup"] == 2 and row["reached_2x"] and not row["regression"]
    assert row["strategy"] == "C1-0/4"
    assert row["task_trace"] == "incomplete" and row["fused_device_us"] == ""


@pytest.mark.parametrize("defect", ["rank", "duplicate", "time", "input", "shape", "mode", "order", "median", "device"])
def test_inconsistent_batch(tmp_path, defect):
    fixture(tmp_path, defect)
    with pytest.raises(ValueError):
        batches(tmp_path)


def test_no_shape_selection(tmp_path):
    fixture(tmp_path)
    with pytest.raises(ValueError, match="missing cases"):
        collect([tmp_path], tmp_path / "partial", "main", [2])
    with pytest.raises(ValueError, match="duplicate shape"):
        collect([tmp_path, tmp_path], tmp_path / "duplicate", "main", [2])


@pytest.mark.parametrize("gate", SYNTHETIC_GATES)
def test_gate_inputs(gate):
    import torch

    raw = torch.arange(64, dtype=torch.bfloat16).reshape(1, 2, 4, 8)
    ref = raw.clone()
    set_gate(raw, gate)
    if gate == "G8":
        ref[..., ::2] = -100
        ref[..., 1::2] = 100
    elif gate != "G0":
        probability = -math.log({"G3": 0.9, "G4": 0.99, "G5": 0.999}.get(gate, 0.9999)) / 5
        ref.fill_(math.log(probability / (1 - probability)))
        if gate == "G7":
            ref[..., 1::2] = torch.arange(1, 64, 2, dtype=ref.dtype).reshape(1, 2, 4, 4)
    assert torch.equal(raw, ref)


@pytest.mark.parametrize("gate", ["G1", "G2", "unknown"])
def test_no_synthetic_model_samples(gate):
    with pytest.raises(ValueError, match="synthetic gate"):
        set_gate(None, gate)


def test_mixed_gates_are_rejected(tmp_path):
    fixture(tmp_path, defect="gate", gate="G7")
    with pytest.raises(ValueError, match="invalid metadata"):
        list(audit_batch(tmp_path, "main", list(cases("main")), csv.writer(io.StringIO()), "G7"))


def test_separate_reports_for_g7(tmp_path, monkeypatch):
    fixture(tmp_path, gate="G7")
    with pytest.raises(ValueError, match="invalid metadata"):
        batches(tmp_path)
    shape = next(cases("main"))
    monkeypatch.setattr("suite_report.cases", lambda suite: iter([shape]))
    out = tmp_path / "reports"
    collect([tmp_path], out, "main", [2], "G7")
    with gzip.open(out / "main_G7_calls.csv.gz", "rt") as source:
        calls = list(csv.DictReader(source))
    assert len(calls) == 24 and {row["gate"] for row in calls} == {"G7"}
    with (out / "main_G7_1.csv").open() as source:
        row, = csv.DictReader(source)
        assert row["gate"] == "G7" and float(row["speedup"]) == 2
    assert not (out / "main_calls.csv.gz").exists()


def test_local_first_label_is_specific_to_direct_c1():
    row = dict(scan=3, cut=0, send_first=True, local_first=True)
    assert strategy(row) == "C1-0/4-send-first-local-first"
    for bad in (dict(scan=1), dict(cut=1), dict(send_first=False), dict(local_first=1)):
        with pytest.raises(ValueError):
            strategy({**row, **bad})
