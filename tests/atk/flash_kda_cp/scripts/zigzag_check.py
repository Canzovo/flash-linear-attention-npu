# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compare a Zigzag handoff against the untiled FP64 reference on CPU."""
import argparse
import json
import math
import os

import torch
import torch_npu

from _kda_cp_plan import build_plan
from matrix import HEADS
from paired import Bridge, digest
from reference import Inputs, recurrent, scan, transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, choices=HEADS, default=32)
    parser.add_argument("--cut", type=int, choices=range(5))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--full-chunks", action="store_true",
                        help="Use 512-token logical pieces to exercise multi-segment Prepare")
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    topology = tuple(reversed(range(world))) if args.reverse else tuple(range(world))
    rank = topology.index(pe)
    bridge = Bridge(rank, world, 3 if args.cut is not None else 0,
                    cut=args.cut, rank_to_pe=topology)
    checks = {}
    # Include local tails on both sides of the turn and a reset exactly at it.
    fingerprints = {}
    widths = (512, 512) if args.full_chunks else (65, 129)
    for width, layout in ((widths[0], "dense"), (widths[1], "packed"), (widths[1], "reset"), (widths[0], "dense")):
        n = width * world * 2
        edges = {"dense": (0, n), "packed": (0, 37, n-43, n), "reset": (0, n//2, n)}[layout]
        plan = build_plan(edges, topology, layout="zigzag")
        local = [t for seg in plan.partitions[rank].segments for t in range(seg.start, seg.stop)]
        torch.manual_seed(413)
        shape = (n, args.heads, 128)
        raw = Inputs(*(torch.randn(s, dtype=torch.bfloat16) for s in [shape]*4 + [shape[:-1]]))
        p = math.log(0.9999) / -5
        raw.gate.fill_(math.log(p / (1-p)))
        a_log = torch.zeros(args.heads)
        tensors = tuple(x[local].transpose(0, 1).contiguous().unsqueeze(0).npu() for x in raw)
        case = dict(partition_layout="zigzag", gate="G6", cu_seqlens=edges, heads=args.heads,
                    tokens=2*width, cp=world)
        inputs = (*tensors, a_log.npu())
        torch.npu.synchronize()
        bridge.prepare(case, inputs[0].device)
        outputs = [bridge(inputs, case, rank).cpu() for _ in range(3)]
        if not all(torch.equal(outputs[0], y) for y in outputs[1:]):
            raise ValueError("unstable output")
        current = digest(outputs[:1])
        if fingerprints.setdefault(layout, current) != current:
            raise ValueError("output changed after a layout switch")
        if pe == 0:
            checks[layout] = (raw, edges)
        torch.save(outputs[0][0], f"result-{layout}-{rank}.pt")
        print(json.dumps(dict(rank=rank, pe=pe, width=width, layout=layout,
                              sha256=digest(outputs[:1]))), flush=True)
    bridge.close()
    for layout, (raw, edges) in checks.items():
        x = transform(raw, normalize=True, sigmoid_beta=True, gate_mode="safe",
                      lower_bound=-5., a_log=a_log)
        expected, _, _ = recurrent(x, edges)
        torch.save(expected, f"gold-{layout}.pt")
        if args.cut is None:
            continue
        mixed = transform(raw, normalize=True, sigmoid_beta=True, gate_mode="safe",
                          lower_bound=-5., a_log=a_log, mixed=True)
        plan = build_plan(edges, topology, layout="zigzag")
        same, entries, exits = scan(mixed, plan, "C1", mixed=True, quarter=args.cut)
        for chain in plan.chains:
            assert not torch.count_nonzero(entries[chain[0]])
            for left, right in zip(chain, chain[1:]):
                assert torch.equal(exits[left], entries[right])
        torch.save(same, f"mixed-{layout}.pt")
    print("validated", pe)


if __name__ == "__main__":
    main()
