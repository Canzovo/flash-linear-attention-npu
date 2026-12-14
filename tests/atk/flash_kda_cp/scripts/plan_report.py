# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Audit msprof Host API markers and report gross plan costs in microseconds."""
import argparse
import csv
import gzip
import json
from decimal import Decimal
from pathlib import Path
from statistics import median

from profile_plans import HITS, LAYERS, ROUNDS, layer_protocol, protocol


MARKER = "AscendCL@aclrtGetDeviceCount"
FENCE = "AscendCL@aclrtSynchronizeDeviceWithTimeout"


def extract(events, steps):
    """Time between marker return and the next marker's entry on one thread."""
    events = [e for e in events if e.get("name") in (MARKER, FENCE) and e["ph"] == "X"]
    if len({(e["pid"], e["tid"]) for e in events}) != 1:
        raise ValueError("missing or ambiguous profile thread")
    steps = list(steps)
    events.sort(key=lambda e: Decimal(e["ts"]))
    timeline = "".join("M" if e["name"] == MARKER else "S" for e in events)
    # The extra fence in a miss drains the queued device metadata upload.
    frames = ["SMMMSMMS" if step[2] in ("build", "layers") else "SMMMMMS" for step in steps]
    pattern = "".join(frames)
    pos = timeline.find(pattern)
    if (not pattern or pos < 0 or timeline.find(pattern, pos+1) >= 0 or
            "MM" in timeline[:pos] or "MM" in timeline[pos+len(pattern):]):
        raise ValueError("incomplete or ambiguous marker sequence")
    for step, frame in zip(steps, frames):
        start, stop = events[pos+3], events[pos+len(frame)-3]
        elapsed = Decimal(start["dur"])
        if not elapsed.is_finite() or elapsed < 0:
            raise ValueError("invalid marker length")
        delta = Decimal(stop["ts"]) - Decimal(start["ts"]) - elapsed
        if not delta.is_finite() or delta <= 0:
            raise ValueError("invalid marker interval")
        yield step, delta
        pos += len(frame)


def summarize(rows, world):
    values = {}
    for row in rows:
        key = row["index"], row["scan"], row["phase"], row["round"], row["rank"]
        if key in values:
            raise ValueError("duplicate rank measurement")
        values[key] = row["duration_us"]

    def worst(index, scan, phase, iteration):
        try:
            return max(values.pop((index, scan, phase, iteration, r)) for r in range(world))
        except KeyError as exc:
            raise ValueError("incomplete rank measurement") from exc

    for i in range(18):
        for scan in (1, 2):
            build = worst(i, scan, "build", 0)
            hits = [worst(i, scan, "hit", t) / HITS for t in range(ROUNDS)]
            controls = [worst(i, scan, "empty", t) / HITS for t in range(ROUNDS)]
            # Do not subtract the loop control when checking the upper bound.
            yield dict(index=i, strategy="C3" if scan == 1 else "C2", build_us=build,
                       hit_us=median(hits), worst_us=max(hits), empty_us=median(controls),
                       at_most_5us=median(hits) <= 5)
    if values:
        raise ValueError("unexpected measurement")


def summarize_layers(rows, world):
    values = {}
    for row in rows:
        key = row["index"], row["scan"], row["calls"], row["round"], row["rank"]
        if row["phase"] != "layers" or key in values:
            raise ValueError("unexpected or duplicate layer measurement")
        values[key] = row["duration_us"]
    for i in range(18):
        for scan in (1, 2):
            for depth in LAYERS:
                try:
                    times = [max(values.pop((i, scan, depth, t, r)) for r in range(world))
                             for t in range(ROUNDS)]
                except KeyError as exc:
                    raise ValueError("incomplete layer measurement") from exc
                yield dict(index=i, strategy="C3" if scan == 1 else "C2", layers=depth,
                           total_us=median(times), per_layer_us=median(times) / depth,
                           worst_per_layer_us=max(times) / depth)
    if values:
        raise ValueError("unexpected measurement")


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(directory, output, layers=False):
    rows = []
    markers = []
    protocol_fn = layer_protocol if layers else protocol
    prefix = "layer" if layers else "plan"
    steps = list(protocol_fn(tuple(range(18))))
    for rank in range(16):
        meta = json.loads((directory / f"plans-{rank}.json").read_text())
        if (meta["rank"], meta["world"], meta["plans"]) != (rank, 16, 36):
            raise ValueError("worker metadata mismatch")
        if (list(map(tuple, meta["samples"])) != steps or
                f"validated {rank}" not in (directory / f"rank{rank}").read_text().splitlines()):
            raise ValueError("incomplete worker")
        if any(len(bytes.fromhex(meta[name])) != 32 for name in ("tree", "doubling")):
            raise ValueError("wrong output digest")
        (path,) = directory.glob(f"profile{rank}/PROF_*/mindstudio_profiler_output/msprof_*.json.gz")
        with gzip.open(path, "rt") as raw:
            events = json.load(raw, parse_float=Decimal)
        selected = [e for e in events if e.get("name") in (MARKER, FENCE) and e["ph"] == "X"]
        for step, duration in extract(selected, steps):
            i, scan, phase, iteration, calls = step
            rows.append(dict(rank=rank, index=i, scan=scan, phase=phase, round=iteration,
                             calls=calls, duration_us=duration))
        origin = min(Decimal(e["ts"]) for e in selected)
        for e in selected:
            markers.append([rank, e["name"], Decimal(e["ts"]) - origin, e["dur"]])
    summary_fn = summarize_layers if layers else summarize
    summary = list(summary_fn(rows, 16))
    output.mkdir(exist_ok=True, parents=True)
    with gzip.open(output / f"{prefix}_markers.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "event", "relative_us", "duration_us"])
        writer.writerows(markers)
    write(output / f"{prefix}_windows.csv", rows)
    write(output / f"{prefix}_costs.csv", summary)
    if layers:
        print(len(rows), "windows", len(summary), "layer groups")
        for depth in LAYERS:
            data = [r["per_layer_us"] for r in summary if r["layers"] == depth]
            print(depth, "layers per_layer_us median", median(data), "max", max(data))
        return
    print(len(rows), "windows", len(summary), "plans",
          sum(r["at_most_5us"] for r in summary), "within target")
    for key in ("build_us", "hit_us", "worst_us", "empty_us"):
        print(key, "median", median(r[key] for r in summary), "max", max(r[key] for r in summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.output, args.layers)
