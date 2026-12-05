"""Extract measured baseline device spans from msprof CSV per rank."""
import argparse
import csv
from pathlib import Path
import re

PREPARE = "ChunkGatedDeltaRuleFwdPrepare"
SUMMARY = "PreProcessFwdKernelMerged"
MERGE = "MergeFwdBwdKernel"
FWD_H = "ChunkFwdH"
FWD_O = "ChunkFwdO"


def profile_rows(path):
    rows = []
    for table in path.rglob("op_summary_*.csv"):
        with table.open(encoding="utf-8-sig", newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def collect_profile(root, ranks):
    for path in sorted(root.glob("rank_*")):
        rank = int(re.fullmatch(r"rank_(\d+)", path.name).group(1))
        order = (PREPARE, SUMMARY, MERGE, FWD_H, FWD_O) if rank else (PREPARE, SUMMARY, FWD_H, FWD_O)
        rows = profile_rows(path)
        def matches(row, name):
            return any(name in row.get(key, "") for key in ("OP Type", "Op Type", "OP Name", "Op Name"))
        spans = []
        start = None
        selected = {}
        for row in sorted(rows, key=lambda r: float(r.get("Task Start Time(us)", 0))):
            stamp = float(row["Task Start Time(us)"])
            duration = float(row["Task Duration(us)"])
            if matches(row, order[0]):
                start = stamp
                selected = {order[0]: duration}
                continue
            if start is None:
                continue
            for name in order[1:]:
                if matches(row, name):
                    selected[name] = duration
                    if name == order[-1] and list(selected) == list(order):
                        spans.append((stamp + duration - start, selected))
                    break
        if not spans:
            raise RuntimeError(f"{path.name}: complete prepare/summary/fwd_h/fwd_o span not found")
        ranks[rank] = spans[-1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("--cp", required=True, type=int)
    args = p.parse_args()
    ranks = {}
    collect_profile(args.profile, ranks)
    if set(ranks) != set(range(args.cp)):
        raise RuntimeError(f"expected {args.cp} rank profiles, got {len(ranks)}")
    for rank, (elapsed, durations) in sorted(ranks.items()):
        stages = " ".join(f"{name}={value:.3f}" for name, value in durations.items())
        print(f"rank={rank} span_us={elapsed:.3f} {stages}")
    print(f"max_rank_span_us={max(span[0] for span in ranks.values()):.3f}")
