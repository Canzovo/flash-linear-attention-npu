# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Count ranks that exceed half the paired end-to-end baseline."""
import csv
import gzip
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median


def inspect_case(rows, world, rounds):
    """Use one fixed budget per shape. Include all ranks before reducing each round."""
    if world < 1 or rounds < 1:
        raise ValueError("positive world and hot round count required")
    times = {}
    for row in rows:
        rank, step, kind = int(row["rank"]), int(row["round"]), row["variant"]
        key = (step, kind, rank)
        if not 0 <= rank < world or not 0 <= step <= rounds or kind not in ("base", "fused"):
            raise ValueError("out of range record")
        if key in times:
            raise ValueError("duplicate record")
        host, device = Decimal(row["duration_us"]), Decimal(row["device_us"])
        if any(not x.is_finite() or x <= 0 for x in (host, device)):
            raise ValueError("invalid duration")
        if kind == "fused" and (int(row["tasks"]) != 1 or Decimal(row["kernel"]) != device):
            raise ValueError("expected one fused kernel")
        times[key] = (host, device)
    if len(times) != 2 * world * (rounds + 1):
        raise ValueError("incomplete rank or round coverage")

    hot = range(1, rounds + 1)
    base = median(max(times[t, "base", r][0] for r in range(world)) for t in hot)
    target = base / 2
    # Host and device maxima may occur on different ranks. Do not subtract
    # unrelated peaks or compare timestamps across machines.
    group = [[times[t, "fused", r] for r in range(world)] for t in hot]
    result = dict(base_us=base, budget_us=target)
    for j, label in enumerate(("host", "device")):
        peaks = [max(x[j] for x in step) for step in group]
        counts = [sum(x[j] > target for x in step) for step in group]
        result[label + "_us"] = median(peaks)
        result[label + "_ranks_over"] = median(counts)
        result[label + "_rounds_over"] = sum(p > target for p in peaks)
        result[label + "_counts"] = " ".join(map(str, counts))
    # Pick the lowest rank on ties. Keep the per-round pairs, including
    # any signed measurement gap, to distinguish them from device maxima.
    slowest = [max(range(world), key=lambda r: step[r][0]) for step in group]
    pairs = [step[r] for step, r in zip(group, slowest)]
    gaps = [host - device for host, device in pairs]
    result["slowest_ranks"] = " ".join(map(str, slowest))
    result["slowest_host_us"] = " ".join(str(x[0]) for x in pairs)
    result["same_rank_device_us"] = " ".join(str(x[1]) for x in pairs)
    result["same_rank_gap_us"] = " ".join(map(str, gaps))
    result["median_same_rank_gap_us"] = median(gaps)
    result["shortfall_us"] = max(Decimal(0), result["host_us"] - target)
    return result


def report(coverage, folder):
    expected = defaultdict(dict)
    for row in coverage:
        sample, idx = row["sample"], int(row["index"])
        if idx in expected[sample] or Path(sample).name != sample or not sample:
            raise ValueError("invalid or duplicate sample")
        expected[sample][idx] = row
    if not expected:
        raise ValueError("empty coverage")
    for sample, cases in sorted(expected.items()):
        records = defaultdict(list)
        with gzip.open(folder / (sample + ".csv.gz"), "rt", newline="") as stream:
            for item in csv.DictReader(stream):
                records[int(item["index"])].append(item)
        if records.keys() != cases.keys():
            raise ValueError("coverage and task cases differ")
        for idx, row in sorted(cases.items()):
            metrics = inspect_case(records[idx], int(row["world"]), int(row["rounds"]))
            for source, name in (("base_us", "base_us"), ("fused_us", "host_us"),
                                 ("fused_device_us", "device_us"), ("shortfall_us", "shortfall_us")):
                if Decimal(row[source]) != metrics[name]:
                    raise ValueError(f"{sample} index {idx} inconsistent {source}")
            meta = {k: row[k] for k in ("sample", "index", "world", "heads", "tokens", "layout", "rounds")}
            yield dict(**meta, **metrics)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root / "coverage.csv").open(newline="") as source:
        rows = list(report(csv.DictReader(source), root / "tasks"))
    with (root / "rank_budget.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
