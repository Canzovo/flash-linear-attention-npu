# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Alternate C2/C3 in a single symmetric heap and audit cache reuse."""
import argparse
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
    session = Bridge(rank, world, 1, args.hosts_by_pe)
    records = []
    try:
        for case in shapes:
            for gate in ("G0", "G6"):
                inputs = g0_npu_inputs(case, rank)
                if gate == "G6":
                    step = -math.log(0.9999) / 5
                    inputs[3].fill_(math.log(step / (1 - step)))
                fingerprint = digest(inputs)
                outputs = {}
                for scan in (1, 2, 2, 1, 2, 1):
                    session.scan = scan
                    out = session(inputs, dict(case, gate=gate), rank)
                    if session.last_scan != scan or not torch.isfinite(out).all().item():
                        raise ValueError("wrong strategy or non-finite result")
                    key = "C2" if scan == 2 else "C3"
                    value = digest((out,))
                    if outputs.setdefault(key, value) != value:
                        raise ValueError("result changed after a scan transition")
                records.append(dict(rank=rank, world=world, heads=case["heads"], tokens=case["tokens"],
                                    layout=case["layout"], gate=gate, inputs=fingerprint, **outputs))
        if len(session.cache) != 2 * len(shapes):
            raise ValueError("unexpected device plan count")
    finally:
        session.close()
    with Path(f"switch-{rank}.jsonl").open("x") as handle:
        for row in records:
            print(json.dumps(row), file=handle)
    print("validated", rank, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("main", "extended"), required=True)
    parser.add_argument("--hosts-by-pe", nargs="+", type=int, required=True)
    run(parser.parse_args())
