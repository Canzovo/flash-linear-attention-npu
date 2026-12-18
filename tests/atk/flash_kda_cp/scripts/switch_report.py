# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compare two switch_session runs and their separate msprof captures."""
import argparse
import csv
import json
import statistics as stat
from collections import defaultdict
from pathlib import Path


def records(path, cp):
    rows = [[json.loads(line) for line in (path / f"switch-{r}.jsonl").read_text().splitlines()]
            for r in range(cp)]
    assert rows[0] and all(len(x) == len(rows[0]) for x in rows)
    for i, group in enumerate(zip(*rows)):
        for rank, item in enumerate(group):
            assert item["rank"] == rank
            assert all(item[k] == group[0][k] for k in ("name", "iteration", "loops", "shapes"))
    return rows


def compare(old, new):
    for src, dst in zip(old, new, strict=True):
        for a, b in zip(src, dst, strict=True):
            for k in ("rank", "iteration", "loops", "name", "shapes", "inputs", "outputs"):
                assert a[k] == b[k], (a["name"], a["rank"], k)
            for x, y in zip(a["plan"], b["plan"], strict=True):
                assert x[:3] == y[:3] and x[4] == y[4], (a["name"], x, y)


def measure(rows, field):
    result = defaultdict(list)
    for group in zip(*rows):
        if group[0]["iteration"]:
            result[group[0]["name"]].append(max(item[field] for item in group))
    return result


def profile(path, rows):
    devices = []
    for r in range(len(rows)):
        tasks = []
        for file in (path / f"profile{r}").glob("op_summary*.csv"):
            with file.open(encoding="utf-8-sig") as fp:
                tasks.extend(t for t in csv.DictReader(fp) if "KdaCp" in t["Op Name"])
        tasks.sort(key=lambda x: float(x["Task Start Time(us)"]))
        assert len(tasks) == sum(len(x["plan"]) * x["loops"] for x in rows[r]), (path, r, len(tasks))
        devices.append(tasks)
    samples = defaultdict(list)
    i = 0
    for item in rows[0]:
        for _ in range(item["loops"]):
            values = []
            for route, *_ in item["plan"]:
                assert all(("KdaCpColumns" in tasks[i]["Op Name"]) == (route == 6) for tasks in devices)
                values.append(max(float(tasks[i]["Task Duration(us)"]) for tasks in devices))
                i += 1
            if item["iteration"]:
                samples[item["name"]].append(stat.mean(values))
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cp", type=int)
    parser.add_argument("runs", nargs=4, type=Path, help="base new base_prof new_prof")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    a, b, x, y = [records(p, args.cp) for p in args.runs]
    compare(a, b)
    compare(x, y)
    u, v = measure(a, "e2e"), measure(b, "e2e")
    us, vs = measure(a, "submit"), measure(b, "submit")
    m, n = profile(args.runs[2], x), profile(args.runs[3], y)
    meta = {z["name"]: z for z in b[0]}
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cp", "scenario", "shapes", "plan_rank0", "base_e2e_us", "p0_e2e_us",
                    "speedup", "saved_pct", "base_submit_us", "p0_submit_us", "base_task_us",
                    "p0_task_us", "base_rounds", "p0_rounds", "base_task_rounds", "p0_task_rounds"])
        for key in u:
            base, new, bs, ns, bm, nm = (stat.median(z[key]) for z in (u, v, us, vs, m, n))
            print(args.cp, key, *(round(t, 2) for t in (base, new, base/new, bs, ns, bm, nm)))
            w.writerow([args.cp, key, meta[key]["shapes"], meta[key]["plan"], round(base, 3),
                        round(new, 3), round(base/new, 4), round(100*(1-new/base), 3),
                        *(round(t, 3) for t in (bs, ns, bm, nm)), u[key], v[key], m[key], n[key]])


if __name__ == "__main__":
    main()
