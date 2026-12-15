# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Read paired msprof exports. Do not derive end-to-end latency from kernel sums."""
import argparse
import csv
from decimal import Decimal
import json
import mmap
from pathlib import Path
from statistics import median


def exactly_one(files):
    item, = files
    return item


def read_sync(folder):
    sync = []
    # At CP128 every trace may contain hundreds of MB of unrelated HCCL
    # detail. Decode just the exact API records emitted by msprof 9.3.
    needle = b'{"name":"AscendCL@aclrtSynchronizeDeviceWithTimeout"'
    decoder = json.JSONDecoder(parse_float=Decimal)
    with exactly_one(folder.glob("msprof_*.json")).open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as trace_data:
            pos = 0
            while True:
                pos = trace_data.find(needle, pos)
                if pos < 0:
                    break
                event, _ = decoder.raw_decode(trace_data[pos:pos+4096].decode("utf-8", "ignore"))
                if event.get("ph") == "X":
                    sync.append(event)
                pos += len(needle)
    return sync


def trace(root, rank, calls, host_only=False):
    folder = exactly_one(root.glob(f"profile{rank}/PROF_*/mindstudio_profiler_output"))
    sync = read_sync(folder)
    if not sync or len({(e["pid"], e["tid"]) for e in sync}) != 1:
        raise ValueError("missing or ambiguous host timing thread")
    stamps = sorted(Decimal(e["ts"]) + Decimal(e["dur"]) for e in sync)
    # Two setup fences, then for each call: torch sync, explicit opening
    # fence, torch sync (drains the dispatch queue), explicit closing fence.
    # The final explicit fence is redundant for timing, so use the first
    # completed device synchronization after dispatch as the end.
    if len(stamps) != 4 * calls + 5:
        raise ValueError(f"unexpected synchronization pattern on rank {rank}: {len(stamps)}")
    if host_only:
        for i in range(calls):
            lo, hi = stamps[3+4*i:5+4*i]
            if hi <= lo:
                raise ValueError("invalid host interval")
            yield dict(rank=rank, start_us=str(lo), end_us=str(hi), us=float(hi-lo))
        return
    with exactly_one(folder.glob("op_summary_*.csv")).open(encoding="utf-8-sig") as handle:
        tasks = sorted(csv.DictReader(handle), key=lambda x: Decimal(x["Task Start Time(us)"]))
    # Group device tasks in launch order. Host and device clocks can differ
    # by more than the time of Finalize. Never use one clock to cut the other.
    tasks = [t for t in tasks if not t["Op Name"].startswith("hcom_")]
    windows = []
    active = None
    for task in tasks:
        name = task["Op Name"]
        if "ChunkKdaFwdPrepare" in name or "KdaC" in name:
            if active is not None:
                raise ValueError("new invocation before previous Finalize")
            active = []
        if active is not None:
            active.append(task)
            if "ChunkKdaFwdFinalize" in name or "KdaC" in name:
                windows.append(active)
                active = None
    if active is not None or len(windows) != calls:
        raise ValueError("incomplete device task sequence")
    for i, window in enumerate(windows):
        lo, hi = stamps[3+4*i:5+4*i]
        names = [t["Op Name"] for t in window]
        fused = [n for n in names if "KdaC" in n]
        prep = [n for n in names if "ChunkKdaFwdPrepare" in n]
        if not (fused or prep):
            raise ValueError("unclassified interval")
        if fused:
            if len(window) != 1:
                raise ValueError(f"expected a single kernel, got {names}")
        elif len(prep) != 1 or not all(any(k in n.lower() for n in names)
                                        for k in ("chunkfwdh", "chunkkdafwdfinalize", "allgather")):
            raise ValueError(f"missing three-stage CP tasks in interval {names}")
        total = sum(Decimal(t["Task Duration(us)"]) for t in window)
        if total <= 0:
            raise ValueError("empty device time")
        yield dict(variant="fused" if fused else "base", rank=rank, start_us=str(lo), end_us=str(hi),
                   us=float(hi-lo), device_us=float(total), first_task_us=window[0]["Task Start Time(us)"].strip(),
                   tasks=[(t["Op Name"], float(t["Task Duration(us)"])) for t in window])


def rows(root, world, host_only=False):
    samples = {}
    metadata = set()
    plans = {}
    for rank in range(world):
        log = (root / f"rank{rank}").read_text()
        if f"validated {rank}" not in log.splitlines():
            raise ValueError(f"rank {rank} did not complete channel checks")
        records = (root / f"records-{rank}.jsonl").read_text().splitlines()
        intervals = iter(trace(root, rank, len(records)*2, host_only))
        for line in records:
            data = json.loads(line)
            if data["rank"] != rank or not data["finite"] or not data["stable"]:
                raise ValueError(f"invalid output {data}")
            index, iteration = data["index"], data["iteration"]
            metadata.add((data["suite"], data["gate"]))
            plan = (data["scan"], data.get("cut"), data.get("send_first", False),
                    data.get("local_first", False), data.get("pair_heads", False), data.get("stream_heads", False),
                    data.get("column_heads", False))
            if plans.setdefault(index, plan) != plan:
                raise ValueError("inconsistent strategy for the same case")
            expected = ["base", "fused"] if iteration % 2 == 0 else ["fused", "base"]
            if data["order"] != expected:
                raise ValueError("unexpected dispatch order")
            for variant in data["order"]:
                sample = next(intervals)
                if host_only:
                    sample["variant"] = variant
                if sample["variant"] != variant:
                    raise ValueError(f"unexpected task order {sample}")
                key = (index, iteration, variant)
                group = samples.setdefault(key, {})
                if rank in group:
                    raise ValueError("repeated sample")
                group[rank] = dict(**sample, **data_without_rank(data))
        if next(intervals, None) is not None:
            raise ValueError("extra timed intervals")
    if len(metadata) != 1 or not samples or any(len(group) != world for group in samples.values()):
        raise ValueError("partial CP group")
    return samples


def data_without_rank(data):
    return {k: v for k, v in data.items() if k not in ("rank", "order")}


def hot_median(group, field):
    # With an even number of hot calls the midpoint of two exact decimal
    # durations may change by one binary ulp if averaged as floats.
    return median(Decimal(str(max(x[field] for x in batch))) for batch in group[1:])


def summarize(measurements, world, host_only=False):
    """Validate repeated inputs, outputs and shapes before writing any reports."""
    table = []
    for i in sorted(set(key[0] for key in measurements)):
        iters = sorted({key[1] for key in measurements if key[0] == i})
        if iters != list(range(len(iters))) or len(iters) < 2:
            raise ValueError("incomplete rounds")
        result = {"index": i, "world": world}
        for field in ("heads", "tokens", "layout"):
            values = {r.get(field) for j in iters for r in measurements[i, j, "base"].values()}
            if len(values) > 1:
                raise ValueError(f"inconsistent {field} in the same case")
            if None not in values:
                result[field], = values
        for name in ("base", "fused"):
            group = [list(measurements[i, j, name].values()) for j in iters]
            for rank in range(world):
                if len({measurements[i, j, name][rank]["inputs"] for j in iters}) != 1:
                    raise ValueError("input changed between rounds")
                if len({measurements[i, j, name][rank]["outputs"][name] for j in iters}) != 1:
                    raise ValueError("output changed between rounds")
            result[name+"_first"] = max(x["us"] for x in group[0])
            for field in (("us",) if host_only else ("us", "device_us")):
                result[name+"_"+field] = hot_median(group, field)
        result["rounds"] = len(iters) - 1
        result["reached_2x"] = result["base_us"] >= 2 * result["fused_us"]
        result["regression"] = result["base_us"] < result["fused_us"]
        result["first_speedup"] = round(result["base_first"] / result["fused_first"], 4)
        result["speedup"] = round(result["base_us"] / result["fused_us"], 4)
        result["abs_max"] = max(x["abs_max"] for batch in group for x in batch)
        table.append(result)
    return table


def report(root, world, host_only=False):
    measurements = rows(root, world, host_only)
    table = summarize(measurements, world, host_only)
    prefix = "host_" if host_only else ""
    with (root / (prefix + "intervals.jsonl")).open("w") as handle:
        for group in measurements.values():
            for row in group.values():
                print(json.dumps(row), file=handle)
    with (root / (prefix + "paired.csv")).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("world", type=int)
    parser.add_argument("--host-only", action="store_true",
                        help="Validate all Host fences without claiming device task coverage")
    args = parser.parse_args()
    report(args.directory, args.world, args.host_only)
    print((args.directory / ("host_paired.csv" if args.host_only else "paired.csv")).read_text())
