# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
from decimal import Decimal

import pytest

from scale_report import summarize


def samples():
    for i, host in enumerate(("1", "2", "3", "4", "8", "10")):
        for path in ("fused", "base"):
            yield dict(sample="a", index=str(i), world="32", tokens="4096", heads=str(32*(1+i//2)),
                       layout=("dense", "packed")[i%2], rounds="10", variant=path,
                       host_max_us="8" if path == "base" else host,
                       prepare_us="1", preprocess_us="1", collective_us="1", merge_us="1",
                       copy_us="1", stack_us="1", fwdh_us="1", finalize_us="1",
                       kernel_us=host if path == "fused" else "0")


def test_median_of_ratios_and_equality():
    result, = summarize(reversed(list(samples())))
    assert result["reached_2x"] == 4
    assert result["median_speedup"] == Decimal("2.333333")
    assert result["kernel_us"] == Decimal("3.5")


@pytest.mark.parametrize("change", ["missing", "duplicate", "different", "rounds", "nan", "zero", "partial"])
def test_reject_bad_measurements(change):
    rows = list(samples())
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "different":
        rows[1]["index"] = "99"
    elif change == "rounds":
        rows[1]["rounds"] = "5"
    elif change == "nan":
        rows[0]["host_max_us"] = "NaN"
    elif change == "zero":
        rows[1]["collective_us"] = "0"
    else:
        rows = rows[2:]
    with pytest.raises(ValueError):
        list(summarize(rows))
