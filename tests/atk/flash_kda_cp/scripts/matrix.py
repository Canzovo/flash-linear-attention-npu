# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Generate the three requested HV configurations for each G0 suite."""

import argparse
import json
from itertools import product

HEADS = (32, 64, 96)
SUITES = ("main", "16k", "extended", "extended-16k")


def cases(suite="main"):
    if suite not in SUITES:
        raise ValueError("unknown suite")
    worlds = (16, 32, 64, 128) if suite.startswith("extended") else (2, 4, 8)
    lengths = (16384,) if suite.endswith("16k") else (2048, 4096, 8192)
    for cp, heads, tokens, layout in product(worlds, HEADS, lengths, ("dense", "packed")):
        total = tokens * cp
        edges = [0, total] if layout == "dense" else [0, total // 16, 3 * total // 16, 13 * total // 16, total]
        yield dict(suite=suite, cp=cp, heads=heads, tokens=tokens, layout=layout,
                   cu_seqlens=edges, seed=413, gate="G0", partition_layout="contiguous")


def g0_npu_inputs(case, rank):
    """Match the original NPU RNG order from relay_batch.make_inputs."""
    import torch

    if not 0 <= rank < case["cp"] or case["gate"] != "G0":
        raise ValueError("invalid rank or gate for the original inputs")
    seed = case["seed"] + rank
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    shape = (1, case["heads"], case["tokens"], 128)
    tensors = [torch.empty(s, device="npu", dtype=torch.bfloat16).normal_()
               for s in [shape] * 4 + [shape[:-1]]]
    return (*tensors, torch.zeros(case["heads"], device="npu", dtype=torch.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUITES)
    args = parser.parse_args()
    for row in cases(args.suite):
        print(json.dumps(row))
