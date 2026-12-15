# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compare two complete, matched single-kernel implementations of the same plan."""
import argparse
from decimal import Decimal
from pathlib import Path
from statistics import median

from matrix import SUITES, cases
from suite_report import audit_batch, write_csv


class Fingerprints:
    def __init__(self):
        self.values = {}

    def writerow(self, row):
        _, i, _, _, _, _, _, rank, iteration, path, _, _, _, _, inp, out = row
        key = (i, rank, iteration, path)
        if key in self.values:
            raise ValueError("duplicate call")
        self.values[key] = inp, out


def read_series(folders, suite, shapes, expected, allow_host_only):
    calls = Fingerprints()
    result = {}
    items = (row for folder in folders for row in audit_batch(folder, suite, shapes, calls))
    for item in items:
        i = item["index"]
        if i in result or i not in expected:
            raise ValueError("unexpected or duplicate shape")
        if item["task_trace"] != "complete" and not allow_host_only:
            raise ValueError("implementation comparisons require device traces")
        timings = ["base_us", "fused_us"]
        if item["task_trace"] == "complete":
            timings += ["base_device_us", "fused_device_us"]
        for name in timings:
            value = Decimal(item[name])
            if not value.is_finite() or value <= 0:
                raise ValueError("invalid device or host timing")
        result[i] = item
    if set(result) != expected:
        raise ValueError("incomplete shape set")
    return result, calls.values


def compare(control, candidate, suite, world, tokens, allow_host_only=False):
    control = [control] if isinstance(control, Path) else control
    candidate = [candidate] if isinstance(candidate, Path) else candidate
    if {p.resolve() for p in control} & {p.resolve() for p in candidate}:
        raise ValueError("expected two distinct measurements")
    shapes = list(cases(suite))
    available = {s["tokens"] for s in shapes if s["cp"] == world}
    lengths = available if tokens is None else tokens
    if isinstance(lengths, int):
        lengths = (lengths,)
    if not lengths or len(set(lengths)) != len(lengths) or not set(lengths) <= available:
        raise ValueError("unsupported world or token count, or duplicate length")
    expected = {i for i, s in enumerate(shapes) if s["cp"] == world and s["tokens"] in lengths}
    a, ac = read_series(control, suite, shapes, expected, allow_host_only)
    b, bc = read_series(candidate, suite, shapes, expected, allow_host_only)
    if ac.keys() != bc.keys():
        raise ValueError("call counts or identifiers differ")
    changed = dict.fromkeys(expected, 0)
    for k, value in ac.items():
        if value[0] != bc[k][0] or k[-1] == "base" and value != bc[k]:
            raise ValueError("input or reference changed")
        if value != bc[k]:
            changed[k[0]] += 1
    rows = []
    for i in sorted(expected):
        old, new = a[i], b[i]
        if old["strategy"] != new["strategy"] or old["rounds"] != new["rounds"]:
            raise ValueError("mismatched strategy or rounds")
        result = {k: new[k] for k in ("suite", "index", "world", "heads", "tokens", "layout", "strategy", "rounds")}
        result.update(paired_records=world * (old["rounds"] + 1), changed_fused_outputs=changed[i])
        for name, sample in (("control", old), ("candidate", new)):
            for key in ("base_us", "fused_us", "fused_max_us", "fused_device_us", "task_trace",
                        "speedup", "reached_2x", "abs_max"):
                result[name + "_" + key] = sample[key]
            result[name + "_margin_us"] = sample["base_us"] / 2 - sample["fused_us"]
            for j in range(1, new["rounds"] + 1):
                result[f"{name}_round{j}_us"] = sample[f"fused_round{j}_us"]
        for prefix, key in (("host", "fused_us"), ("device", "fused_device_us"), ("base", "base_us")):
            if not new[key] or not old[key]:
                result[prefix + "_reduction_pct"] = ""
                continue
            gain = 100 * (1 - Decimal(new[key]) / Decimal(old[key]))
            result[prefix + "_reduction_pct"] = round(gain, 6)
        # A faster baseline reduces the time available to hit 2x. Keep
        # that change separate from the savings in the fused kernel path.
        result["budget_change_us"] = (new["base_us"] - old["base_us"]) / 2
        result["fused_savings_us"] = old["fused_us"] - new["fused_us"]
        # Only a timing screen. Numerical acceptance and production routing
        # also require independent validation of the implementation.
        result["max_not_worse"] = new["fused_max_us"] <= old["fused_max_us"]
        percent = 98 if new["rounds"] >= 10 else 95
        result["timing_screen"] = (result["max_not_worse"] and
                                   100 * new["fused_us"] <= percent * old["fused_us"])
        rows.append(result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--world", type=int, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--tokens", type=int, nargs="+", help="Require all shapes for exactly these lengths")
    scope.add_argument("--all-lengths", action="store_true", help="Require every length in the suite for this CP")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--allow-host-only", action="store_true", help="Leave missing device measurements blank")
    args = parser.parse_args()
    rows = compare(args.control, args.candidate, args.suite, args.world, args.tokens, args.allow_host_only)
    write_csv(args.out, rows, list(rows[0]))
    print(len(rows), sum(r["paired_records"] for r in rows), sum(r["changed_fused_outputs"] for r in rows),
          *(round(median(r[k + "_reduction_pct"] for r in rows), 3)
            if all(r[k + "_reduction_pct"] != "" for r in rows) else "incomplete"
            for k in ("host", "device", "base")),
          sum(r["timing_screen"] for r in rows), sum(r["candidate_reached_2x"] for r in rows))
