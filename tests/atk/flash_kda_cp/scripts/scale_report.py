# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compare the distribution of task times across sequence lengths at fixed CP."""
from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median
import sys


def summarize(rows):
    """Take per-shape speedups, then medians across the same layouts and heads."""
    slots = defaultdict(dict)
    meta = {}
    for r in rows:
        cp = int(r["world"])
        key = (cp, int(r["tokens"]), int(r["heads"]), r["layout"])
        if r["variant"] not in ("base", "fused") or r["variant"] in slots[key]:
            raise ValueError("duplicate or invalid path")
        if meta.setdefault(cp, (r["sample"], int(r["rounds"]))) != (r["sample"], int(r["rounds"])):
            raise ValueError("mixed runs for one CP size")
        slots[key][r["variant"]] = r
    if not slots:
        raise ValueError("no matching measurements")
    groups = defaultdict(list)
    for (cp, tokens, heads, layout), pair in sorted(slots.items()):
        if pair.keys() != {"base", "fused"} or pair["base"]["index"] != pair["fused"]["index"]:
            raise ValueError("unpaired shape")
        a, b = pair["base"], pair["fused"]
        base, fused = Decimal(a["host_max_us"]), Decimal(b["host_max_us"])
        comp = {k: Decimal(a[k]) for k in ("prepare_us", "preprocess_us", "collective_us",
                                          "merge_us", "copy_us", "stack_us", "fwdh_us", "finalize_us")}
        comp["kernel_us"] = Decimal(b["kernel_us"])
        if any(not x.is_finite() or x < 0 for x in (base, fused, *comp.values())):
            raise ValueError("invalid duration")
        if not all((base, fused, comp["kernel_us"], comp["collective_us"])):
            raise ValueError("missing duration")
        groups[cp, tokens].append(((heads, layout), base, fused, comp))
    expected = {(h, layout) for h in (32, 64, 96) for layout in ("dense", "packed")}
    for (cp, tokens), shapes in sorted(groups.items()):
        if {r[0] for r in shapes} != expected:
            raise ValueError("incomplete head and layout matrix")
        speeds = [base / fused for _, base, fused, _ in shapes]
        columns = {k: median(x[3][k] for x in shapes) for k in shapes[0][3]}
        yield dict(cp=cp, tokens=tokens, rounds=meta[cp][1], sample=meta[cp][0],
                   cases=len(shapes), reached_2x=sum(s >= 2 for s in speeds),
                   median_speedup=round(median(speeds), 6), **columns)


if __name__ == "__main__":
    source, output, *samples = sys.argv[1:]
    with Path(source).open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["sample"] in samples]
    if {r["sample"] for r in rows} != set(samples):
        raise ValueError("unknown sample")
    report = list(summarize(rows))
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
