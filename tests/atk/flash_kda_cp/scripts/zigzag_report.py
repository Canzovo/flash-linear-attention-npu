# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Aggregate one completed zigzag_check.py run in logical rank order."""
import argparse
from pathlib import Path
import torch
from _kda_cp_plan import build_plan


def compare(directory, world):
    for pe in range(world):
        if f"validated {pe}" not in (directory / f"rank{pe}").read_text().splitlines():
            raise RuntimeError(f"unvalidated channel on PE {pe}")
    for layout in ("dense", "packed", "reset"):
        reference = torch.load(directory / f"gold-{layout}.pt", weights_only=True)
        total = len(reference)
        edges = {"dense": (0, total), "packed": (0, 37, total-43, total),
                 "reset": (0, total//2, total)}[layout]
        plan = build_plan(edges, range(world), layout="zigzag")
        actual = torch.empty_like(reference)
        for rank, partition in enumerate(plan.partitions):
            x = torch.load(directory / f"result-{layout}-{rank}.pt", weights_only=True)
            for seg in partition.segments:
                actual[seg.start:seg.stop] = x[seg.local_start:seg.local_start+seg.stop-seg.start]
        diff = (actual - reference).abs()
        if not torch.isfinite(diff).all():
            raise ValueError("nonfinite output")
        mid = total // 2
        print(layout, "max_abs", diff.max().item(), "turn_max_abs", diff[mid-1:mid+1].max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("world", type=int)
    args = parser.parse_args()
    compare(args.directory, args.world)
