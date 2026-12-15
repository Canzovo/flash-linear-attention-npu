# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Exact-shape offline calibration for the A3 CP benchmark bridge.

All ranks open the same immutable file before initialization. No timing probes,
tensor reads, rank-local choices or calibration updates in a forward call.
G0/G6 fingerprints are development checks. Do not export these as ATK approval.
"""
import argparse
import csv
import gzip
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from statistics import median

from schedule import Evidence

VERSION = "a3-arch22-bf16-k128-safe-gate-c2-c3-v1"
FAMILY_VERSION = "a3-arch22-bf16-k128-safe-gate-c1-c2-c3-v1"
HEAP = 192 << 20


def signature(library, pes, hosts, *, family=False):
    if not 2 <= len(pes) <= 128 or sorted(pes) != list(range(len(pes))) or len(pes) != len(hosts) or min(hosts) < 0:
        raise ValueError("invalid topology")
    return dict(version=FAMILY_VERSION if family else VERSION,
                library=hashlib.sha256(Path(library).read_bytes()).hexdigest(),
                pes=list(pes), hosts=list(hosts))


def choose(row):
    reference = tuple(row["C3"])
    tree = tuple(row["C2"])
    if not reference or not tree or any(type(t) not in (float, int) for t in reference + tree):
        return 1
    evidence = Evidence(row["identical"] is True, row["validated"] is True, HEAP,
                        tree, reference, max(tree) <= max(reference))
    return 2 if evidence.eligible(HEAP) else 1


def choose_family(row):
    """Only measured and numerically matched routes can displace C3."""
    reference = tuple(row["C3"])
    if not reference or any(type(t) not in (int, float) for t in reference):
        return 1
    best, elapsed = 1, median(reference)
    for name, scan in (("C2", 2), ("C1_0", 3)):
        candidate = row[name]
        times = tuple(candidate["times"])
        if not times or any(type(t) not in (int, float) for t in times):
            continue
        evidence = Evidence(candidate["identical"] is True, candidate["validated"] is True,
                            HEAP, times, reference, max(times) <= max(reference))
        if evidence.eligible(HEAP) and median(times) < elapsed:
            best, elapsed = scan, median(times)
    return best


class ScanPolicy:
    """One fixed library, topology and gate mode per session. C3 on cache miss."""

    def __init__(self, path, library, pes, hosts):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.family = data["signature"]["version"] == FAMILY_VERSION
        if data["signature"] != signature(library, pes, hosts, family=self.family):
            raise ValueError("profile build, topology or version mismatch")
        self.pes = tuple(pes)
        self.routes = {}
        for row in data["rows"]:
            key = (tuple(row["edges"]), row["heads"], row["layout"])
            if key in self.routes or key[2] != "contiguous":
                raise ValueError("duplicate or unsupported calibrated partition")
            self.routes[key] = choose_family(row) if self.family else choose(row)

    def route(self, plan, heads):
        if plan.rank_to_pe != self.pes:
            raise ValueError("Rank-to-PE mapping changed")
        if plan.layout != "contiguous":
            raise ValueError("calibrated scans only support contiguous partitions")
        scan = self.routes.get((plan.boundaries, heads, plan.layout), 1)
        if scan == 2 and any(len(runs) > 8 or any(len(run) > 16 for run in runs) for runs in plan.groups):
            return 1
        return scan


def measurements(folder, world, name):
    rows = {}
    with (folder / "extended_18.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            index = int(row["index"])
            if int(row["world"]) != world or row["strategy"] != name or index in rows:
                raise ValueError("wrong calibration series")
            rows[index] = row
    values = {}
    with gzip.open(folder / "extended_calls.csv.gz", "rt", newline="") as f:
        for x in csv.DictReader(f):
            index, rank, repeat = (int(x[k]) for k in ("index", "rank", "round"))
            key = (index, rank, repeat, x["variant"])
            if x["strategy"] != name or key in values or int(x["world"]) != world:
                raise ValueError("duplicate or unexpected sample")
            values[key] = (x["input_sha256"], x["output_sha256"], Decimal(x["duration_us"]))
    result = {}
    for i, row in rows.items():
        times, fingerprints = [], {}
        for j in range(int(row["rounds"]) + 1):
            for variant in ("base", "fused"):
                call = []
                for rank in range(world):
                    inp, out, elapsed = values.pop((i, rank, j, variant))
                    if fingerprints.setdefault((rank, variant), (inp, out)) != (inp, out):
                        raise ValueError("unstable input or output")
                    call.append(elapsed)
                if variant == "fused" and j:
                    times.append(max(call))
        if median(times) != Decimal(row["fused_us"]):
            raise ValueError("invalid timing summary")
        result[i] = (list(map(float, times)), fingerprints)
    if values:
        raise ValueError("unexpected calls")
    return result


def verify_weak(directory, scan, shapes, world):
    records = {}
    for rank in range(world):
        with (directory / f"records-{rank}.jsonl").open() as f:
            for line in f:
                x = json.loads(line)
                i = x["index"]
                shape = shapes[i]
                key = i, rank, x["iteration"]
                if (key in records or x["rank"] != rank or x["scan"] != scan or x["gate"] != "G6"
                        or x["suite"] != "extended" or not x["stable"] or not x["finite"]
                        or any(shape[k] != x[k] for k in ("heads", "tokens", "layout"))):
                    raise ValueError("unexpected weak-decay record")
                records[key] = (x["inputs"], x["outputs"]["base"], x["outputs"]["fused"])
    if set(records) != {(i, r, j) for i in shapes for r in range(world) for j in range(3)}:
        raise ValueError("incomplete weak-decay checks")
    return records


def confirmation(directory, scan, world, shapes, series):
    """Recheck the actual matched hot calls, not only the reported median."""
    from suite_report import audit_batch

    name = "C2" if scan == 2 else "C3"
    seen = set()

    class Calls:
        def writerow(self, row):
            _, i, cp, _, _, _, strategy, rank, _, variant, _, _, _, _, inp, out = row
            if cp != world or strategy != name or series[i][1][rank, variant] != (inp, out):
                raise ValueError("new workload or changed output in follow-up")

    result = {}
    for row in audit_batch(directory, "extended", shapes, Calls()):
        i = row["index"]
        if i in seen or row["rounds"] < 10 or row["world"] != world or row["strategy"] != name:
            raise ValueError("invalid confirmation")
        seen.add(i)
        result[i] = [float(row[f"fused_round{j}_us"]) for j in range(1, row["rounds"] + 1)]
    return result


def build(library, hosts, tree, doubling, weak_tree, weak_doubling, confirm_tree=None, confirm_doubling=None):
    """Use validated suite reports from this build with identity Rank to PE mapping."""
    from matrix import cases

    world = len(hosts)
    matrix = list(cases("extended"))
    shapes = {i: s for i, s in enumerate(matrix) if s["cp"] == world}
    a, b = measurements(tree, world, "C2"), measurements(doubling, world, "C3")
    if not shapes or a.keys() != b.keys() or a.keys() != shapes.keys():
        raise ValueError("shape mismatch between calibration and workload")
    wa, wb = verify_weak(weak_tree, 2, shapes, world), verify_weak(weak_doubling, 1, shapes, world)
    if bool(confirm_tree) != bool(confirm_doubling):
        raise ValueError("confirmation requires both paths")
    ca, cb = {}, {}
    if confirm_tree:
        ca = confirmation(confirm_tree, 2, world, matrix, a)
        cb = confirmation(confirm_doubling, 1, world, matrix, b)
        if ca.keys() != cb.keys():
            raise ValueError("different confirmation cases")
    rows = []
    for i, shape in shapes.items():
        if (any(a[i][1][k][0] != b[i][1][k][0] or k[1] == "base" and a[i][1][k] != b[i][1][k]
                for k in a[i][1]) or any(wa[k][:2] != wb[k][:2] for k in wa if k[0] == i)):
            raise ValueError("different inputs or reference")
        identical = a[i][1] == b[i][1] and all(wa[k] == wb[k] for k in wa if k[0] == i)
        tree_times, scan_times = a[i][0], b[i][0]
        if i in ca:
            # A retest always supersedes its screening series, even if it regresses.
            tree_times, scan_times = ca[i], cb[i]
        rows.append(dict(edges=shape["cu_seqlens"], heads=shape["heads"], layout=shape["partition_layout"],
                         C2=tree_times, C3=scan_times, validated=True, identical=identical))
    return dict(signature=signature(library, range(world), hosts), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("library", "tree", "doubling", "weak_tree", "weak_doubling", "out"):
        parser.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--confirm-tree", type=Path)
    parser.add_argument("--confirm-doubling", type=Path)
    parser.add_argument("--hosts-by-pe", nargs="+", type=int, required=True)
    args = parser.parse_args()
    profile = build(args.library, args.hosts_by_pe, args.tree, args.doubling,
                    args.weak_tree, args.weak_doubling, args.confirm_tree, args.confirm_doubling)
    args.out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    def center(values):
        return median(Decimal(str(t)) for t in values)

    for row in profile["rows"]:
        print(row["heads"], row["edges"][-1] // len(args.hosts_by_pe), len(row["edges"])-1,
              row["identical"], center(row["C2"]), center(row["C3"]), choose(row))
