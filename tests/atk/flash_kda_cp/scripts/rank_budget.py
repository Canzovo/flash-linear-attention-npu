# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Count ranks that exceed half the paired end-to-end baseline."""
import csv
import gzip
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median


_BASE_STAGES = {
    "collective": ("collective",),
    "local": ("prepare", "fwdh", "finalize"),
    "preprocess": ("preprocess",),
    "merge": ("merge",),
    "other": ("copy", "stack", "zero"),
}


def _stage_times(row, device):
    """Older exports have totals only. Never fill a missing stage with zero."""
    names = [name for group in _BASE_STAGES.values() for name in group]
    if not any(name in row for name in names):
        return None
    if any(row.get(name) in (None, "") for name in names):
        raise ValueError("incomplete baseline stage breakdown")
    values = {name: Decimal(row[name]) for name in names}
    if any(not t.is_finite() or t < 0 for t in values.values()) or sum(values.values()) != device:
        raise ValueError("inconsistent baseline task durations")
    if any(not values[k] for k in ("prepare", "fwdh", "finalize", "collective")):
        raise ValueError("empty required baseline stage")
    return {key: sum(values[k] for k in group) for key, group in _BASE_STAGES.items()}


def inspect_case(rows, world, rounds):
    """Use one fixed budget per shape. Include all ranks before reducing each round."""
    if world < 1 or rounds < 1:
        raise ValueError("positive world and hot round count required")
    times = {}
    stages = {}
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
        if kind == "base":
            stages[step, rank] = _stage_times(row, device)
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
    detailed = stages[0, 0] is not None
    if any((item is not None) != detailed for item in stages.values()):
        raise ValueError("inconsistent baseline stage coverage")
    for j, label in enumerate(("host", "device")):
        # Attribute each fraction to the rank that set its own denominator.
        # Median-of-ratios also keeps the two middle rounds paired.
        ranks = [max(range(world), key=lambda r: times[t, "base", r][j]) for t in hot]
        result[f"base_{label}_ranks"] = " ".join(map(str, ranks))
        for stage in _BASE_STAGES:
            result[f"base_{label}_{stage}_pct"] = median(
                100 * stages[t, rank][stage] / times[t, "base", rank][j]
                for t, rank in zip(hot, ranks)
            ) if detailed else ""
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
                # Current exports supply the two times but omit their derived gap.
                if source == "shortfall_us" and source not in row:
                    continue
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
