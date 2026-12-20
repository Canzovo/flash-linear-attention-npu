# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Check an interleaved C3 run, then export raw ranks and critical-path medians."""
import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from matrix import cases


MATRIX = list(cases()) + list(cases("extended"))


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def tasks(folder):
    rows = []
    for path in folder.glob("op_summary*.csv"):
        with path.open(encoding="utf-8-sig") as f:
            rows.extend(r for r in csv.DictReader(f) if "KdaCp" in r["Op Name"])
    return sorted(rows, key=lambda row: Decimal(row["Task Start Time(us)"]))


def read_run(folder, lib_hash, ranks, details):
    cp = json.loads((folder / "ab-0.jsonl").read_text().splitlines()[0])["cp"]
    ids = [i for i, row in enumerate(MATRIX) if row["cp"] == cp and
           (cp > 8 or i in (36, 38, 40))]
    assert ids and len(list(folder.glob("ab-*.jsonl"))) == cp
    seq = [(i, v, t) for i in ids for t in range(6)
           for v in ((1, 0) if (i + t) % 2 else (0, 1))]
    elapsed = defaultdict(list)
    for rank in range(cp):
        log = (folder / f"rank{rank}").read_text().splitlines()
        assert f"library {lib_hash}" in log and f"validated {rank}" in log
        rec = [json.loads(x) for x in (folder / f"ab-{rank}.jsonl").read_text().splitlines()]
        trace = tasks(folder / f"profile{rank}")
        assert len(rec) == len(trace) == len(seq), (cp, rank, len(rec), len(trace))
        data = {}
        for (i, v, t), row, op in zip(seq, rec, trace):
            c = MATRIX[i]
            assert (rank, cp, i, v, t) == tuple(row[k] for k in ("rank", "cp", "idx", "v", "it"))
            signature = (row["inputs"], row["outputs"], row["allocation"])
            assert row["match"] and data.setdefault(i, signature) == signature, (i, v, t, rank)
            name = op["Op Name"]
            assert ("KdaCpScanMR" in name) == bool(v) and "KdaCpScan" in name and row["route"] == 1
            main = row["main"]
            assert main == (16 if c["heads"] == 32 else 24)
            assert f"ELi{main}ELNS_10PrepPolicyE{6 if main == 16 else 0}E" in name
            us = float(op["Task Duration(us)"])
            assert us > 0
            elapsed[i, v, t].append(us)
            ranks.append(dict(cp=cp, hv=c["heads"], tokens=c["tokens"], layout=c["layout"],
                              primary=main, rank=rank, variant=("doubling", "multiroot")[v],
                              iteration=t, us=us, local_bytes=row["allocation"]["local_bytes"],
                              symmetric_bytes=row["allocation"]["symmetric_bytes"],
                              input_sha256=row["inputs"], output_sha256=row["outputs"]))
    for i in ids:
        c = MATRIX[i]
        times = [[max(elapsed[i, v, t]) for t in range(1, 6)] for v in (0, 1)]
        a, b = map(statistics.median, times)
        details.append(dict(cp=cp, hv=c["heads"], tokens=c["tokens"], layout=c["layout"],
                            primary=16 if c["heads"] == 32 else 24, doubling_us=a, multiroot_us=b,
                            mr_change_pct=round((b / a - 1) * 100, 4),
                            mr_wins=sum(y < x for x, y in zip(*times)),
                            doubling_hot=" ".join(map(str, times[0])),
                            multiroot_hot=" ".join(map(str, times[1]))))


if __name__ == "__main__":
    _, lib, *runs = sys.argv
    digest = hashlib.sha256(Path(lib).read_bytes()).hexdigest()
    rank_rows, case_rows = [], []
    for run in runs:
        read_run(Path(run), digest, rank_rows, case_rows)
    assert case_rows and len(case_rows) == len({
        (r["cp"], r["hv"], r["tokens"], r["layout"]) for r in case_rows})
    write("C3_cases.csv", case_rows)
    write("C3_ranks.csv", rank_rows)
