# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Audit single-gate timing intervals and export per-shape end-to-end comparisons."""

import argparse
import csv
import gzip
import json
from decimal import Decimal
from pathlib import Path
from statistics import median

from matrix import SUITES, SYNTHETIC_GATES, cases


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, data, keys):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)


def strategy(row):
    scan = row["scan"]
    cut = row.get("cut")
    send_first = row.get("send_first", False)
    if type(send_first) is not bool or (send_first and scan not in (1, 3)):
        raise ValueError("invalid outgoing segment order")
    local_first = row.get("local_first", False)
    if type(local_first) is not bool or (local_first and (scan != 3 or cut != 0 or not send_first)):
        raise ValueError("invalid terminal segment order")
    pair_heads = row.get("pair_heads", False)
    if type(pair_heads) is not bool or (pair_heads and (scan != 3 or cut != 0 or not send_first)):
        raise ValueError("invalid paired strategy")
    stream = row.get("stream_heads", False)
    if type(stream) is not bool or (stream and (scan != 3 or cut != 0 or not send_first or local_first or pair_heads)):
        raise ValueError("invalid dedicated producer strategy")
    columns = row.get("column_heads", False)
    if type(columns) is not bool or (columns and (scan != 3 or cut != 0 or not send_first or local_first or
                                                pair_heads or stream)):
        raise ValueError("invalid split-column strategy")
    if columns:
        return "C1-0/4-send-first-columns"
    if stream:
        return "C1-0/4-send-first-stream"
    if local_first or pair_heads:
        return "C1-0/4-send-first" + ("-local-first" if local_first else "") + ("-paired" if pair_heads else "")
    if scan == 3 and cut in range(5):
        return f"C1-{cut}/4" + ("-send-first" if send_first else "")
    if cut is not None or scan not in (0, 1, 2):
        raise ValueError("unknown scan or cut")
    if send_first:
        return "C3-send-first-inout"
    return {0: "C0", 1: "C3", 2: "C2"}[scan]


def audit_batch(directory, suite, shapes, calls, gate="G0"):
    if gate not in SYNTHETIC_GATES:
        raise ValueError("expected a synthetic gate")
    host = read_csv(directory / "host_paired.csv")
    device = directory / "paired.csv"
    tasks = {int(x["index"]): x for x in read_csv(device)} if device.exists() else {}
    if len({int(x["index"]) for x in host}) != len(host):
        raise ValueError("duplicate index in paired report")
    records = {}
    fingerprints = {}
    modes = {}
    errors = {}
    with (directory / "host_intervals.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            x = json.loads(line)
            i, j, name, rank = x["index"], x["iteration"], x["variant"], x["rank"]
            if not 0 <= i < len(shapes):
                raise ValueError("unexpected case index")
            shape = shapes[i]
            if (x["suite"] != suite or x["gate"] != gate or not x["finite"] or not x["stable"] or
                    name not in ("base", "fused") or not 0 <= rank < shape["cp"] or
                    any(x[k] != shape[k] for k in ("heads", "tokens", "layout"))):
                raise ValueError(f"invalid metadata at {i}/{rank}")
            duration = Decimal(x["end_us"]) - Decimal(x["start_us"])
            if not duration.is_finite() or duration <= 0 or duration != Decimal(str(x["us"])):
                raise ValueError("invalid synchronization boundary")
            mode = strategy(x)
            if modes.setdefault(i, mode) != mode:
                raise ValueError("inconsistent strategy")
            fp = x["inputs"], x["outputs"]["base"], x["outputs"]["fused"]
            if fingerprints.setdefault((i, rank), fp) != fp:
                raise ValueError("inconsistent input or output fingerprint")
            group = records.setdefault((i, j, name), {})
            if rank in group:
                raise ValueError("duplicate rank")
            group[rank] = duration
            errors[i] = max(errors.get(i, 0), x["abs_max"])
            calls.writerow([suite, i, shape["cp"], shape["heads"], shape["tokens"], shape["layout"],
                            mode, rank, j, name, x["start_us"], x["end_us"], duration,
                            x["abs_max"], fp[0], x["outputs"][name]] + ([gate] if gate != "G0" else []))
    if set(modes) != {int(r["index"]) for r in host} or (tasks and set(tasks) != set(modes)):
        raise ValueError("unmatched case records")
    for row in host:
        i = int(row["index"])
        shape = shapes[i]
        n = int(row["rounds"])
        if n < 5 or int(row["world"]) != shape["cp"]:
            raise ValueError("insufficient paired calls or wrong world size")
        result = dict(suite=suite, index=i, world=shape["cp"], heads=shape["heads"], tokens=shape["tokens"],
                      layout=shape["layout"], strategy=modes[i], rounds=n, abs_max=errors[i])
        if gate != "G0":
            result["gate"] = gate
        for name in ("base", "fused"):
            times = []
            for j in range(n + 1):
                group = records.pop((i, j, name), {})
                if len(group) != shape["cp"]:
                    raise ValueError("missing rank in timed group")
                times.append(max(group.values()))
            hot = median(times[1:])
            if times[0] != Decimal(row[name + "_first"]) or hot != Decimal(row[name + "_us"]):
                raise ValueError("timings do not reproduce paired report")
            result[name + "_us"] = hot
            result[name + "_first"] = times[0]
            result[name + "_max_us"] = max(times[1:])
            for j in range(1, n + 1):
                result[f"{name}_round{j}_us"] = times[j]
            if i in tasks and any(row[k] != tasks[i][k] for k in
                                  ("world", "heads", "tokens", "layout", "rounds", name + "_us", name + "_first")):
                raise ValueError("device and host traces disagree")
            result[name + "_device_us"] = tasks[i][name + "_device_us"] if i in tasks else ""
        result["task_trace"] = "complete" if i in tasks else "incomplete"
        result["speedup"] = round(result["base_us"] / result["fused_us"], 6)
        result["reached_2x"] = result["base_us"] >= 2 * result["fused_us"]
        result["regression"] = result["base_us"] < result["fused_us"]
        yield result
    if records:
        raise ValueError("extra timed calls")


def collect(directories, out, suite, worlds, gate="G0"):
    shapes = list(cases(suite))
    permitted = {x["cp"] for x in shapes}
    if not worlds:
        worlds = permitted
    if not set(worlds).issubset(permitted):
        raise ValueError("unexpected CP")
    expected = {i for i, t in enumerate(shapes) if t["cp"] in worlds}
    out.mkdir(exist_ok=True, parents=True)
    entries = {}
    # Keep historical G0 filenames and the positional column order used by calibration.
    prefix = suite if gate == "G0" else f"{suite}_{gate}"
    raw = out / (prefix + "_calls.csv.gz")
    partial = raw.with_suffix(".part")
    with gzip.open(partial, "wt", newline="", encoding="utf-8") as handle:
        calls = csv.writer(handle)
        calls.writerow(["suite", "index", "world", "heads", "tokens", "layout", "strategy", "rank",
                        "round", "variant", "start_us", "end_us", "duration_us", "abs_max",
                        "input_sha256", "output_sha256"] + (["gate"] if gate != "G0" else []))
        for directory in directories:
            for row in audit_batch(directory, suite, shapes, calls, gate):
                i = row["index"]
                if i in entries or i not in expected:
                    raise ValueError("unexpected or duplicate shape")
                entries[i] = row
        if entries.keys() != expected:
            raise ValueError(f"missing cases {sorted(expected - entries.keys())}")
    data = [entries[i] for i in sorted(entries)]
    columns = ["suite", "index", "world", "heads", "tokens", "layout", "strategy", "base_us", "fused_us",
               "speedup", "reached_2x", "regression", "abs_max", "task_trace"]
    columns.extend(sorted(set().union(*(set(x) for x in data)) - set(columns)))
    write_csv(out / f"{prefix}_{len(data)}.csv", data, columns)
    write_csv(out / f"{prefix}_below_2x.csv", [x for x in data if not x["reached_2x"]], columns)
    write_csv(out / f"{prefix}_regressions.csv", [x for x in data if x["regression"]], columns)
    partial.replace(raw)
    for cp in sorted(worlds):
        rows = [x for x in data if x["world"] == cp]
        speeds = [r["base_us"] / r["fused_us"] for r in rows]
        print(cp, len(rows), sum(r["reached_2x"] for r in rows), sum(r["regression"] for r in rows),
              *(round(float(y), 4) for y in (min(speeds), median(speeds), max(speeds))),
              sum(r["task_trace"] == "complete" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=SUITES)
    parser.add_argument("--gate", choices=SYNTHETIC_GATES, default="G0")
    parser.add_argument("--worlds", nargs="+", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    collect(args.directories, args.out, args.suite, args.worlds, args.gate)
