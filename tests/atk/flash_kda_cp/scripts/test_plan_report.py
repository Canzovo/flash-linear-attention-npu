# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
from decimal import Decimal

import pytest

from plan_report import FENCE, MARKER, extract, summarize, summarize_layers
from profile_plans import HITS, LAYERS, ROUNDS, layer_protocol, protocol


def records(tags):
    return [dict(pid=1, tid=8, ph="X", name=MARKER if tag == "M" else FENCE,
                 ts=str(10 * i), dur="0.5") for i, tag in enumerate(tags)]


def test_schedule():
    data = list(protocol((0, 1)))
    assert len(data) == 4 * (1 + 2 * ROUNDS)
    assert all(x[2:] == ("build", 0, 1) for x in data[:4])
    assert data[4] == (0, 2, "hit", 0, HITS)
    assert data[12] == (1, 1, "empty", 1, HITS)
    assert all(x[4] == HITS for x in data[4:])


def test_markers():
    steps = [(0, 1, "build", 0, 1), (0, 1, "hit", 0, HITS)]
    events = records("MSSMMMSMMSSMMMMMSM")
    events.append(dict(name="unrelated", ph="X"))
    assert list(extract(events[::-1], steps)) == [
        (steps[0], Decimal("19.5")), (steps[1], Decimal("9.5"))]


@pytest.mark.parametrize("defect", ["length", "duration", "negative", "extra", "thread", "missing", "empty"])
def test_broken_markers(defect):
    data = records("SMMMMMS")
    if defect == "length":
        data[3]["dur"] = "NaN"
    if defect == "duration":
        data[3]["dur"] = "10"
    if defect == "negative":
        data[3]["dur"] = "-1"
    if defect == "extra":
        data += records("SMMMMMS")
    if defect == "thread":
        data[0]["tid"] = 1
    if defect == "missing":
        del data[1]
    if defect == "empty":
        data = []
    with pytest.raises(ValueError):
        list(extract(data, [(0, 1, "hit", 0, HITS)]))


def measurements():
    for index, scan, phase, iteration, calls in protocol(range(18)):
        for rank in range(2):
            us = 100 if phase == "build" else 1 if phase == "empty" else 4 + rank
            yield dict(index=index, scan=scan, rank=rank, phase=phase, round=iteration,
                       duration_us=Decimal(us*calls))


def test_rank_max_before_median():
    rows = list(measurements())
    costs = list(summarize(rows, 2))
    assert len(costs) == 36
    assert all(r["at_most_5us"] and r["hit_us"] == 5 for r in costs)
    for item in rows:
        if item["phase"] == "hit" and item["rank"] == 1 and item["round"] < 3:
            item["duration_us"] += 1
    assert not any(r["at_most_5us"] for r in summarize(rows, 2))
    with pytest.raises(ValueError):
        list(summarize(rows + [rows[0]], 2))
    with pytest.raises(ValueError):
        list(summarize(rows[:-1], 2))


def test_layer_windows():
    steps = list(layer_protocol(range(18)))
    assert len(steps) == len(set(steps)) == 36 * ROUNDS * len(LAYERS)
    assert all(s[2] == "layers" and s[4] in LAYERS for s in steps)
    assert list(extract(records("SMMMSMMS"), steps[:1])) == [(steps[0], Decimal("19.5"))]
    with pytest.raises(ValueError):
        list(extract(records("SMMMMMS"), steps[:1]))


def test_layer_amortization():
    rows = [dict(index=i, scan=scan, rank=rank, phase=p, round=t, calls=d,
                 duration_us=Decimal(128 + rank * d + 400 * (t == 0)))
            for i, scan, p, t, d in layer_protocol(range(18)) for rank in range(2)]
    costs = list(summarize_layers(rows, 2))
    assert len(costs) == 36 * len(LAYERS)
    for row in costs:
        assert row["per_layer_us"] == 128 / row["layers"] + 1
        assert row["worst_per_layer_us"] == 528 / row["layers"] + 1
    for bad in (rows[:-1], rows + [rows[-1]], rows + [dict(rows[0], rank=3)]):
        with pytest.raises(ValueError):
            list(summarize_layers(bad, 2))
