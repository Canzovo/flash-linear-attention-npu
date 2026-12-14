# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Split existing paired Host intervals at entry to the final device sync."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

from paired_report import exactly_one, read_sync


def match_sync(events, calls):
    """Use one Host clock. Do not place device tasks on the Host timeline."""
    if not calls or len(events) != 4 * len(calls) + 5:
        raise ValueError("unexpected number of sync events")
    if len({(e["pid"], e["tid"]) for e in events}) != 1:
        raise ValueError("ambiguous timing thread")
    times = []
    for e in events:
        start, duration = Decimal(str(e["ts"])), Decimal(str(e["dur"]))
        if not start.is_finite() or not duration.is_finite() or duration < 0:
            raise ValueError("invalid sync event")
        times.append((start, start + duration))
    times.sort()
    if any(a[1] > b[0] for a, b in zip(times, times[1:])):
        raise ValueError("overlapping sync events")
    records = []
    seen = set()
    for i, row in enumerate(sorted(calls, key=lambda x: Decimal(x["start_us"]))):
        _, lo = times[3 + 4*i]
        begin, hi = times[4 + 4*i]
        key = row["index"], row["iteration"], row["variant"]
        if key in seen or row["variant"] not in ("base", "fused"):
            raise ValueError("invalid or duplicate call")
        seen.add(key)
        if (lo != Decimal(row["start_us"]) or hi != Decimal(row["end_us"]) or
                hi <= lo or hi - lo != Decimal(str(row["us"]))):
            raise ValueError("sync endpoints disagree with paired timing")
        records.append(dict(index=key[0], round=key[1], variant=key[2], rank=row["rank"],
                            duration_us=hi-lo, before_sync_us=begin-lo, sync_us=hi-begin))
    return records


def split(root, world):
    if world <= 0:
        raise ValueError("invalid world")
    grouped = [[] for _ in range(world)]
    with (root / "intervals.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line, parse_float=Decimal)
            if row["rank"] not in range(world):
                raise ValueError("rank outside group")
            grouped[row["rank"]].append(row)
    output, reference = [], None
    for rank, rows in enumerate(grouped):
        folder = exactly_one(root.glob(f"profile{rank}/PROF_*/mindstudio_profiler_output"))
        local = match_sync(read_sync(folder), rows)
        order = [(r["index"], r["round"], r["variant"]) for r in local]
        if reference is not None and order != reference:
            raise ValueError("inconsistent case order across ranks")
        reference = order
        output.extend(local)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("world", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    windows = split(args.directory, args.world)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(windows[0]))
        writer.writeheader()
        writer.writerows(windows)
