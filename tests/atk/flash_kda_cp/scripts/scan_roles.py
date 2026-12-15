# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compare pipeline counters at fixed logical workloads in a paired CP batch."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
from statistics import median

from _kda_cp_plan import build_plan
from fused_pipes import FIELDS, positive
from matrix import cases
from scan_links import fixed_cuts


def partition_roles(plan, strategy):
    """Return the actual number of local summary chunks, entries and exits per logical rank."""
    if plan.layout != "contiguous":
        raise ValueError("expected contiguous scan measurements")
    if strategy == "C3-send-first-inout":
        strategy = "C3"
    cut = re.fullmatch(r"C1-([0-4])/4(?:-send-first)?", strategy)
    if cut is None and strategy not in ("C0", "C2", "C3"):
        raise ValueError("unknown benchmark strategy")
    for rank, part in enumerate(plan.partitions):
        incoming = outgoing = chunks = 0
        for seg in part.segments:
            chain = plan.chains[seg.seq]
            before, after = seg.slot != chain[0].slot, seg.slot != chain[-1].slot
            incoming += before
            outgoing += after
            # Match KdaCpScan. A terminal C3 segment only consumes a prefix.
            if (strategy == "C2" and (before or after)) or (strategy == "C3" and after):
                chunks += seg.chunks
        if cut:
            chunks = sum(fixed_cuts(plan, rank, int(cut[1])))
        yield len(part.segments), incoming, outgoing, chunks


def inspect_case(job, shape, records):
    world, rounds = int(job["world"]), int(job["rounds"])
    if rounds < 1 or job["task_trace"] != "complete" or world != shape["cp"]:
        raise ValueError("invalid paired case")
    if any(str(shape[k]) != str(job[k]) for k in ("suite", "heads", "tokens", "layout")):
        raise ValueError("shape and suite disagree")
    plan = build_plan(shape["cu_seqlens"], range(world), layout=shape["partition_layout"])
    buckets = defaultdict(list)
    for rank, role in enumerate(partition_roles(plan, job["strategy"])):
        buckets[role].append(rank)
    by_round = defaultdict(dict)
    for item in records:
        step, rank = int(item["round"]), int(item["rank"])
        if (int(item["index"]) != int(job["index"]) or step not in range(rounds + 1) or
                rank not in range(world) or rank in by_round[step]):
            raise ValueError("unexpected or duplicate pipeline record")
        by_round[step][rank] = {k: positive(item[k]) for k in ("duration_us", "device_us", *FIELDS)}
    if len(by_round) != rounds + 1 or any(len(ranks) != world for ranks in by_round.values()):
        raise ValueError("incomplete rank or round coverage")
    hot = [by_round[j] for j in range(1, rounds + 1)]
    winners = {}
    for key, field in (("duration_us", "fused_us"), ("device_us", "fused_device_us")):
        winners[key] = [max(range(world), key=lambda r: step[r][key]) for step in hot]
        peaks = [step[r][key] for step, r in zip(hot, winners[key])]
        if median(peaks) != positive(job[field]):
            raise ValueError("pipeline records do not match paired peaks")
    for role, ranks in sorted(buckets.items()):
        row = {k: job[k] for k in ("suite", "world", "index", "heads", "tokens", "layout", "strategy", "rounds")}
        row.update(zip(("segments", "incoming", "outgoing", "summary_chunks"), role))
        row.update(ranks=" ".join(map(str, ranks)),
                   slowest_host_rounds=sum(r in ranks for r in winners["duration_us"]),
                   slowest_device_rounds=sum(r in ranks for r in winners["device_us"]))
        # Keep paired ranks in the same cohort even if the slowest rank changes.
        for key in ("duration_us", "device_us", *FIELDS):
            row[key] = median(median(step[r][key] for r in ranks) for step in hot)
        yield row


def report(jobs, pipes):
    shapes, grouped, seen = {}, defaultdict(list), set()
    for r in pipes:
        grouped[int(r["index"])].append(r)
    for job in jobs:
        idx, suite = int(job["index"]), job["suite"]
        if suite not in shapes:
            shapes[suite] = list(cases(suite))
        if len(shapes) != 1 or idx not in range(len(shapes[suite])) or idx in seen:
            raise ValueError("invalid or duplicate case in batch")
        seen.add(idx)
        yield from inspect_case(job, shapes[suite][idx], grouped.pop(idx, []))
    if grouped or not seen:
        raise ValueError("unmatched pipeline cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("pipes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.pipes.suffix == ".gz" else open
    with args.jobs.open(newline="") as jobs, opener(args.pipes, "rt", newline="") as pipes:
        result = list(report(csv.DictReader(jobs), csv.DictReader(pipes)))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
