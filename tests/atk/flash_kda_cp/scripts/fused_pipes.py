# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Join mixed-core counters to verified single-kernel calls on the device clock."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import gzip
import json
from pathlib import Path

from paired_report import exactly_one, read_sync, rows as paired_rows, summarize
from sync_windows import match_sync


TIMES = ("aicore_time", "aic_mac_time", "aic_scalar_time", "aic_mte1_time", "aic_mte2_time",
         "aic_fixpipe_time", "aiv_time", "aiv_vec_time", "aiv_scalar_time", "aiv_mte2_time",
         "aiv_mte3_time")
FIELDS = {k + "_us": k + "(us)" for k in TIMES}
FIELDS["cube_utilization_pct"] = "cube_utilization(%)"


def positive(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("missing device measurement") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("invalid device measurement")
    return number


def join(rows, calls, rank):
    tasks = {}
    for task in rows:
        if "KdaC" not in task["Op Name"]:
            continue
        ts = positive(task["Task Start Time(us)"])
        if ts in tasks:
            raise ValueError("duplicate fused task timestamp")
        tasks[ts] = task
    matched, order = [], set()
    for call in calls:
        key = call["index"], call["iteration"]
        if call["rank"] != rank or call["variant"] != "fused" or key in order:
            raise ValueError("unexpected call identity")
        order.add(key)
        task = tasks.pop(positive(call["first_task_us"]), None)
        if task is None or task["Task Type"] != "MIX_AIC":
            raise ValueError("expected one mixed-core task")
        device = positive(task["Task Duration(us)"])
        if (device != positive(call["device_us"]) or len(call["tasks"]) != 1 or
                call["tasks"][0][0] != task["Op Name"] or positive(call["tasks"][0][1]) != device):
            raise ValueError("fused task differs from the paired measurement")
        values = {name: positive(task.get(src)) for name, src in FIELDS.items()}
        matched.append(dict(index=key[0], rank=rank, round=key[1], duration_us=positive(call["us"]),
                            device_us=device, **values))
    if tasks or not matched:
        raise ValueError("unmatched device measurements")
    return matched


def scan_sequence(rows, windows, stream_cases=(), column_cases=()):
    """Match ordered scan launches without assigning times to baseline kernels."""
    if set(column_cases).intersection(stream_cases):
        raise ValueError("conflicting kernel selection")
    scans = [r for r in rows if "KdaC" in r["Op Name"]]
    calls = [w for w in windows if w["variant"] == "fused"]
    if not calls or len(scans) != len(calls):
        raise ValueError("incomplete or extra scan tasks")
    scans.sort(key=lambda t: positive(t["Task Start Time(us)"]))
    result = []
    last = None
    for task, w in zip(scans, calls):
        start = positive(task["Task Start Time(us)"])
        expected = ("KdaCpColumns" if column_cases and w["index"] in column_cases else
                    "KdaCpStream" if stream_cases and w["index"] in stream_cases else "KdaCpScan")
        if last == start or task["Task Type"] != "MIX_AIC" or expected not in task["Op Name"]:
            raise ValueError("ambiguous or invalid scan task")
        last = start
        fields = {name: positive(task.get(src)) for name, src in FIELDS.items()}
        result.append(dict(**w, device_us=positive(task["Task Duration(us)"]), **fields))
    return result


def collect_scan(root, world):
    """Require a full group and all Host pairs, even when msprof lost a baseline task."""
    groups = paired_rows(root, world, host_only=True)
    summarize(groups, world, host_only=True)
    result, reference = [], None
    for rank in range(world):
        folder = exactly_one(root.glob(f"profile{rank}/PROF_*/mindstudio_profiler_output"))
        calls = [group[rank] for group in groups.values()]
        windows = match_sync(read_sync(folder), calls)
        order = [(w["index"], w["round"], w["variant"]) for w in windows]
        if reference is not None and order != reference:
            raise ValueError("inconsistent rank order")
        reference = order
        with exactly_one(folder.glob("op_summary_*.csv")).open(encoding="utf-8-sig", newline="") as stream:
            stream_cases = {row["index"] for row in calls if row.get("stream_heads", False)}
            column_cases = {row["index"] for row in calls if row.get("column_heads", False)}
            result.extend(scan_sequence(csv.DictReader(stream), windows, stream_cases, column_cases))
    return result


def collect(root, world):
    if world <= 0:
        raise ValueError("invalid group size")
    ranks = [[] for _ in range(world)]
    with (root / "intervals.jsonl").open() as stream:
        for line in stream:
            call = json.loads(line, parse_float=Decimal)
            if call["variant"] not in ("base", "fused") or call["rank"] not in range(world):
                raise ValueError("invalid rank or variant")
            if call["variant"] == "fused":
                ranks[call["rank"]].append(call)
    reference, result = None, []
    for rank, calls in enumerate(ranks):
        folder = exactly_one(root.glob(f"profile{rank}/PROF_*/mindstudio_profiler_output"))
        with exactly_one(folder.glob("op_summary_*.csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = join(csv.DictReader(stream), calls, rank)
        keys = [(r["index"], r["round"]) for r in rows]
        if reference is not None and keys != reference:
            raise ValueError("inconsistent rank coverage")
        reference = keys
        result.extend(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("world", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scan-only", action="store_true",
                        help="Check complete KdaCpScan or KdaCpStream sequences against Host pairs independently of baseline tasks")
    args = parser.parse_args()
    reader = collect_scan if args.scan_only else collect
    records = reader(args.directory, args.world)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
