# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compute per-rank C2 matrix products and FP32 traffic from the actual plan."""
import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from scan_links import LEVELS, LOCAL_LEVELS, tree_links, tree_wave_safe

STRIDE = 2 * LEVELS + 3
WORKERS = 1 << LOCAL_LEVELS
MATRIX = 128 * 128 * 4


@dataclass(frozen=True)
class TreeWork:
    rank: int
    pe: int
    roots: int
    local_merges: int
    root_merges: int
    products: int
    peak_worker_products: int
    send_bytes: int
    receive_bytes: int
    local_copy_bytes: int


def work(plan, heads, mode, *, levels=LOCAL_LEVELS):
    """Count only scan edges. A local merge adds one application on descent."""
    if type(heads) is not int or not 1 <= heads <= 128:
        raise ValueError("invalid head count")
    if mode not in ("fixed", "copy", "retain", "wave"):
        raise ValueError("unknown C2 ownership mode")
    rotate = mode == "wave" and tree_wave_safe(plan)
    result = []
    for rank, part in enumerate(plan.partitions):
        roots = local = root = send = receive = copied = 0
        products = [0] * WORKERS
        tables = {}
        for head in range(heads):
            wave, worker = divmod(head, WORKERS)
            owner = WORKERS - 1 if mode == "fixed" else worker
            if rotate:
                owner = (owner + wave) % WORKERS
            if owner not in tables:
                tables[owner] = tree_links(plan, rank, owner, levels=levels)
            table = tables[owner]
            if len(table) != len(part.segments) * STRIDE:
                raise ValueError("tree table shape mismatch")
            count = 0
            for i in range(0, len(table), STRIDE):
                row = table[i:i + STRIDE]
                for d in range(LEVELS):
                    rx = int(row[d] >= 0)
                    tx = int(row[LEVELS + d] >= 0)
                    send += (2 * tx + (d < levels) * rx)
                    receive += (2 * rx + (d < levels) * tx)
                    if d < levels:
                        local += rx
                        count += 3 * rx
                        if mode == "copy" and ((owner >> d) & 1) == 0:
                            copied += 2 * rx
                    else:
                        root += rx
                        count += 2 * rx
                roots += row[-3]
                send += int(row[-1] >= 0)
                receive += int(row[-2] >= 0)
            products[worker] += count
        result.append(TreeWork(rank, plan.rank_to_pe[rank], roots, local, root, sum(products),
                               max(products), send * MATRIX, receive * MATRIX, copied * MATRIX))
    if sum(x.send_bytes - x.receive_bytes for x in result):
        raise ValueError("unbalanced scan payload")
    return result


def report():
    from _kda_cp_plan import build_plan
    from matrix import cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--levels", type=int, choices=range(1, LOCAL_LEVELS + 1), default=LOCAL_LEVELS)
    args = parser.parse_args()
    with args.out.open("w", newline="") as stream:
        writer = None
        for case in cases("extended"):
            if case["tokens"] != 8192:
                continue
            cp, heads = case["cp"], case["heads"]
            plan = build_plan(case["cu_seqlens"], range(cp), hosts_by_pe=tuple(i // 16 for i in range(cp)))
            for mode in ("fixed", "copy", "retain", "wave"):
                for row in work(plan, heads, mode, levels=args.levels):
                    data = dict(cp=cp, heads=heads, layout=case["layout"], mode=mode, levels=args.levels, **asdict(row))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(data))
                        writer.writeheader()
                    writer.writerow(data)


if __name__ == "__main__":
    report()
