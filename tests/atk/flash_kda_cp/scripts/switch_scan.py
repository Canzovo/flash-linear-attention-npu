# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Alternate CP strategies in one symmetric heap and audit plan and output reuse."""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path

import torch

from matrix import cases, g0_npu_inputs
from paired import Bridge, digest


def run(args):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    shapes = [x for x in cases(args.suite) if x["cp"] == world]
    if not shapes or len(args.hosts_by_pe) != world or min(args.hosts_by_pe) < 0:
        raise ValueError("invalid world or topology")
    # Use explicit test dispatch. No calibration file, online timing or tensor-dependent routing.
    session = Bridge(rank, world, 1, args.hosts_by_pe, route_mask=7 if args.family else 3)
    visits = [(1, None), (2, None), (2, None), (1, None), (2, None), (1, None)]
    records = []
    try:
        if args.family:
            size = session.lib.kda_family_bytes
            size.restype = ct.c_size_t
            size.argtypes = []
            allocation = size()
            if not 0 < allocation:
                raise ValueError("unexpected shared allocation")
            if rank == 0:
                print("family allocation", allocation, flush=True)
            # One homogeneous, globally selected template per invocation.
            # Exercise both directions and a cache hit for every cut.
            visits = [(1, None), (3, 0), (2, None), (3, 1), (3, 2), (3, 3)]
            visits += [(2, None), (3, 3), (1, None), (3, 2), (3, 1), (3, 0)]
        for case in shapes:
            for gate in ("G0", "G6"):
                inputs = g0_npu_inputs(case, rank)
                if gate == "G6":
                    step = -math.log(0.9999) / 5
                    inputs[3].fill_(math.log(step / (1 - step)))
                fingerprint = digest(inputs)
                outputs = {}
                for scan, quarter in visits:
                    session.scan, session.cut = scan, quarter
                    session.send_first = scan == 3
                    session.prepare(case, inputs[0].device)
                    out = session(inputs, dict(case, gate=gate), rank)
                    if session.last_scan != scan or not torch.isfinite(out).all().item():
                        raise ValueError("wrong strategy or non-finite result")
                    key = f"C1_{quarter}" if scan == 3 else ("C2" if scan == 2 else "C3")
                    value = digest((out,))
                    if outputs.setdefault(key, value) != value:
                        raise ValueError("result changed after a scan transition")
                if digest(inputs) != fingerprint:
                    raise ValueError("input changed after a scan transition")
                records.append(dict(rank=rank, world=world, heads=case["heads"], tokens=case["tokens"],
                                    layout=case["layout"], gate=gate, inputs=fingerprint, **outputs))
        if len(session.cache) != len(set(visits)) * len(shapes):
            raise ValueError("unexpected device plan count")
    finally:
        session.close()
    with Path(f"switch-{rank}.jsonl").open("x") as handle:
        for row in records:
            print(json.dumps(row), file=handle)
    print("validated", rank, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("main", "16k", "extended", "extended-16k"), required=True)
    parser.add_argument("--hosts-by-pe", nargs="+", type=int, required=True)
    parser.add_argument("--family", action="store_true", help="Include C1 cuts with TEST_CP_FAMILY=1")
    run(parser.parse_args())
