# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import csv
from decimal import Decimal
import gzip

import pytest

from rank_budget import inspect_case, report


def sample():
    for t, (base, fused) in enumerate((
        ((900, 1000), ((700, 600), (800, 790))),
        ((18, 16), ((10, 10), (13, 9))),
        ((20, 22), ((12, 11), (9, 9))),
    )):
        for rank, (a, (b, c)) in enumerate(zip(base, fused)):
            for path, host, device in (("base", a, a - 1), ("fused", b, c)):
                yield dict(index=7, rank=rank, round=t, variant=path,
                           duration_us=str(host), device_us=str(device),
                           kernel=str(device if path == "fused" else 0),
                           tasks=1 if path == "fused" else 5)


def test_rank_first_and_strict_budget():
    result = inspect_case(reversed(list(sample())), 2, 2)
    assert result["base_us"] == 20
    assert result["budget_us"] == 10
    assert result["host_us"] == Decimal("12.5")
    assert result["host_counts"] == "1 1"
    assert result["device_counts"] == "0 1"
    assert result["device_us"] == Decimal("10.5")
    assert result["device_ranks_over"] == 0.5
    assert result["shortfall_us"] == Decimal("2.5")


def test_slowest_host_and_device_on_different_ranks():
    result = inspect_case(reversed(list(sample())), 2, 2)
    assert result["slowest_ranks"] == "1 0"
    assert result["slowest_host_us"] == "13 12"
    assert result["same_rank_device_us"] == "9 11"
    assert result["same_rank_gap_us"] == "4 1"
    assert result["median_same_rank_gap_us"] == Decimal("2.5")


def test_slowest_ties_are_deterministic_and_gaps_are_signed():
    rows = list(sample())
    for row in rows:
        if row["round"] == 1 and row["variant"] == "fused":
            row["duration_us"] = "9.5"
    result = inspect_case(reversed(rows), 2, 2)
    assert result["slowest_ranks"] == "0 0"
    assert result["same_rank_gap_us"] == "-0.5 1"


@pytest.mark.parametrize("edit", [
    dict(rank=2), dict(round=-1), dict(variant="x"), dict(duration_us="NaN"),
    dict(device_us="-1"), dict(kernel="0"), dict(tasks=2),
])
def test_invalid(edit):
    rows = list(sample())
    rows[-1].update(edit)
    with pytest.raises(ValueError):
        inspect_case(rows, 2, 2)


def test_round_integrity():
    rows = list(sample())
    for changed in (rows[1:], rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError):
            inspect_case(changed, 2, 2)


def test_match_coverage(tmp_path):
    data = list(sample())
    with gzip.open(tmp_path / "run.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    row = dict(sample="run", index="7", heads="32", tokens="8192", layout="packed",
               world="2", rounds="2", base_us="20", fused_us="12.5",
               fused_device_us="10.5", shortfall_us="2.5")
    output, = report([row], tmp_path)
    assert output["host_rounds_over"] == 2 and output["device_rounds_over"] == 1
    compact = dict(row)
    del compact["shortfall_us"]
    assert list(report([compact], tmp_path)) == [output]
    for invalid in ([], [dict(row, shortfall_us="0")], [row, row], [dict(row, index="5")], [dict(row, fused_us="12")]):
        with pytest.raises(ValueError):
            list(report(invalid, tmp_path))


def breakdown():
    rows = list(sample())
    for row in rows:
        if row["variant"] == "base":
            row.update(prepare="1", fwdh="1", finalize="1", preprocess="0", merge="0",
                       copy="0", stack="0", zero=0)
            if row["round"] == 1 and row["rank"] == 1:
                row["device_us"] = "20"
            row["collective"] = str(Decimal(row["device_us"]) - 3)
    return rows


def test_baseline_shares_use_same_round_and_rank():
    result = inspect_case(reversed(breakdown()), 2, 2)
    assert result["base_host_ranks"] == "0 1"
    assert result["base_device_ranks"] == "1 1"
    assert result["base_host_local_pct"] == (Decimal(300) / 18 + Decimal(300) / 22) / 2
    assert result["base_device_collective_pct"] == (Decimal(1700) / 20 + Decimal(1800) / 21) / 2
    assert inspect_case(sample(), 2, 2)["base_host_local_pct"] == ""


@pytest.mark.parametrize("change", ("missing", "total", "negative", "nonfinite", "partial", "empty"))
def test_reject_invalid_stage_coverage(change):
    rows = breakdown()
    if change == "missing":
        del rows[0]["collective"]
    elif change == "partial":
        rows[0] = next(sample())
    elif change == "empty":
        rows[0].update(prepare="0", merge="1")
    elif change == "negative":
        rows[0].update(stack="-1", copy="1")
    elif change == "nonfinite":
        rows[0]["prepare"] = "NaN"
    else:
        rows[0]["merge"] = "0.5"
    with pytest.raises(ValueError):
        inspect_case(rows, 2, 2)
