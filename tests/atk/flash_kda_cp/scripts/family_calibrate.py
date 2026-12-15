# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Build an offline profile from three same-build msprof series and a mixed-session replay.

This development bridge compares C1 zero cut with send-first, C2 and C3.
G0 and G6 identity is a regression gate, not formal accuracy approval.
"""
import argparse
import json
from pathlib import Path

from scan_policy import signature


def read_switch(folder, shapes, world):
    records = {}
    by_shape = {(x["heads"], x["tokens"], x["layout"]): i for i, x in shapes.items()}
    if len(shapes) != len(by_shape):
        raise ValueError("ambiguous shape")
    for rank in range(world):
        if f"validated {rank}" not in (folder / f"rank{rank}").read_text().splitlines():
            raise ValueError("incomplete mixed session")
        for line in (folder / f"switch-{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            i = by_shape.get((row["heads"], row["tokens"], row["layout"]))
            key = i, rank, row["gate"]
            if (i is None or row["world"] != world or row["rank"] != rank or
                    row["gate"] not in ("G0", "G6") or key in records):
                raise ValueError("unexpected switch record")
            for name in ("inputs", "C3", "C2", "C1_0", "C1_1", "C1_2", "C1_3"):
                value = row.get(name)
                if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
                    raise ValueError("invalid fingerprint")
            records[key] = row
    if len(records) != 2 * world * len(shapes):
        raise ValueError("missing switch records")
    return records


def timings(folder, suite, matrix, expected, world, name, switched, reference):
    from suite_report import audit_batch

    mode = {"C3": "C3", "C2": "C2", "C1_0": "C1-0/4-send-first"}[name]

    class Check:
        def writerow(self, row):
            _, i, cp, _, _, _, route, rank, _, path, _, _, _, _, inputs, output = row
            if i not in expected or cp != world or route != mode:
                raise ValueError("unexpected strategy or partition")
            replay = switched[i, rank, "G0"]
            if inputs != replay["inputs"]:
                raise ValueError("different replay input")
            if path == "base":
                if reference.setdefault((i, rank), output) != output:
                    raise ValueError("different baseline")
            elif output != replay[name]:
                raise ValueError("different strategy output after a switch")

    values = {}
    for row in audit_batch(folder, suite, matrix, Check()):
        i = row["index"]
        if i in values or row["task_trace"] != "complete" or row["strategy"] != mode:
            raise ValueError("invalid or incomplete calibration")
        values[i] = [float(row[f"fused_round{j}_us"]) for j in range(1, row["rounds"] + 1)]
    if values.keys() != expected.keys():
        raise ValueError("incomplete shape matrix")
    return values


def build(library, hosts, suite, switch, cut, tree, doubling):
    from matrix import cases

    world = len(hosts)
    matrix = list(cases(suite))
    shapes = {i: s for i, s in enumerate(matrix) if s["cp"] == world}
    if not shapes:
        raise ValueError("suite has no such CP group")
    common = read_switch(switch, shapes, world)
    reference = {}
    durations = {name: timings(folder, suite, matrix, shapes, world, name, common, reference)
                 for name, folder in (("C3", doubling), ("C2", tree), ("C1_0", cut))}
    rows = []
    for i, shape in shapes.items():
        row = dict(edges=shape["cu_seqlens"], heads=shape["heads"],
                   layout=shape["partition_layout"], C3=durations["C3"][i])
        for key in ("C2", "C1_0"):
            if len(durations[key][i]) != len(row["C3"]):
                raise ValueError("unmatched round counts")
            same = all(common[i, rank, gate][key] == common[i, rank, gate]["C3"]
                       for rank in range(world) for gate in ("G0", "G6"))
            row[key] = dict(identical=same, validated=True, times=durations[key][i])
        rows.append(row)
    return dict(signature=signature(library, range(world), hosts, family=True), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("library", "switch", "cut", "tree", "doubling", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--suite", required=True, choices=("main", "extended", "16k"))
    parser.add_argument("--hosts-by-pe", nargs="+", type=int, required=True)
    args = parser.parse_args()
    policy = build(args.library, args.hosts_by_pe, args.suite, args.switch, args.cut, args.tree, args.doubling)
    args.out.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
