# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Check complete C2/C3 device sequences when the baseline trace is truncated."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median

from fused_pipes import FIELDS, positive
from paired_report import exactly_one, rows


def ordered_scans(tasks, expected, rank):
    """Require a complete device sequence before associating tasks with launches."""
    scan = []
    for task in tasks:
        name = task["Op Name"]
        if "KdaC" not in name:
            continue
        if "KdaCpScan" not in name or task["Task Type"] != "MIX_AIC":
            raise ValueError(f"unexpected fused kernel on rank {rank}")
        scan.append((positive(task["Task Start Time(us)"]), task))
    if len(scan) != expected or not scan:
        raise ValueError(f"rank {rank} expected {expected} scan tasks, found {len(scan)}")
    if len({ts for ts, _ in scan}) != len(scan):
        raise ValueError(f"duplicate scan task on rank {rank}")
    result = []
    for _, task in sorted(scan, key=lambda x: x[0]):
        pipes = {field: positive(task.get(src)) for field, src in FIELDS.items()}
        result.append(dict(device_us=positive(task["Task Duration(us)"]), **pipes))
    return result


def scan_tasks(tasks, calls, rank):
    """Match by launch order on each clock. Never use a Host window to cut device time."""
    scan = ordered_scans(tasks, len(calls), rank)
    ordered = sorted(calls, key=lambda x: Decimal(x["start_us"]))
    seen, result = set(), []
    previous = None
    for call, task in zip(ordered, scan):
        key = call["index"], call["iteration"]
        if (key in seen or call["rank"] != rank or call["variant"] != "fused"
                or call["scan"] not in (1, 2)):
            raise ValueError("invalid scan call")
        seen.add(key)
        lo, hi = Decimal(call["start_us"]), Decimal(call["end_us"])
        duration = positive(call["us"])
        if not lo.is_finite() or not hi.is_finite() or hi - lo != duration or (
                previous is not None and previous > lo):
            raise ValueError("inconsistent host timing")
        previous = hi
        result.append(dict(index=key[0], rank=rank, round=key[1], duration_us=duration, **task))
    return result


def peak_task(records, world):
    """Keep every pipe from the slowest task, breaking ties by smaller rank."""
    records = list(records)
    if type(world) is not int or world < 1 or len(records) != world:
        raise ValueError("expected one task per rank")
    if any(type(r["rank"]) is not int for r in records) or {r["rank"] for r in records} != set(range(world)):
        raise ValueError("missing or duplicate rank")
    keys = {(r["index"], r["round"], r.get("tag"), r.get("build")) for r in records}
    if len(keys) != 1:
        raise ValueError("inconsistent launch across ranks")
    times = {r["rank"]: positive(r["device_us"]) for r in records}
    peak = max(records, key=lambda r: (times[r["rank"]], -r["rank"]))
    return dict(peak, rank_gap_us=times[peak["rank"]] - median(times.values()))


def collect(root, world):
    """Require validated calls, stable outputs and complete coverage on every rank."""
    if world < 1:
        raise ValueError("invalid CP group size")
    samples = rows(root, world, host_only=True)
    fused = [group for (_, _, variant), group in samples.items() if variant == "fused"]
    reference, records = None, []
    for rank in range(world):
        folder = exactly_one(root.glob(f"profile{rank}/PROF_*/mindstudio_profiler_output"))
        with exactly_one(folder.glob("op_summary_*.csv")).open(encoding="utf-8-sig", newline="") as stream:
            local = scan_tasks(csv.DictReader(stream), [group[rank] for group in fused], rank)
        keys = [(r["index"], r["round"]) for r in local]
        if reference is not None and keys != reference:
            raise ValueError("inconsistent scan order across ranks")
        reference = keys
        records.extend(local)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("world", type=int)
    parser.add_argument("output", type=Path, help="New CSV for scan tasks only, without baseline device times")
    args = parser.parse_args()
    records = collect(args.directory, args.world)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
