# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""G0 switch benchmark. Build switch_batch.cpp as a shared test driver."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from host_g0 import Info, Operator, Shape
from matrix import g0_npu_inputs
from paired import check, digest


class Call(ct.Structure):
    _fields_ = [("shape", Shape), ("buffers", ct.c_void_p * 7), ("info", Info)]


def scenarios(cp):
    if cp == 2:
        return [
            ("reuse", [(32, 2048, 0)]),
            ("same", [(32, 2048, 0)]),
            ("short-only", [(32, 1, 0), (32, 64, 0)]),
            ("length-1", [(32, 16384, 0), (32, 1, 0)]),
            ("length-32", [(32, 16384, 0), (32, 32, 0)]),
            ("length-64", [(32, 16384, 0), (32, 64, 0)]),
            ("layout", [(32, 2048, 0), (32, 2048, 1)]),
            ("layout-long", [(32, 8192, 0), (32, 8192, 1)]),
            ("split", [(32, 2048, 0), (40, 2048, 0), (48, 2048, 0)]),
            ("unaligned", [(32, 2048, 0), (32, 2048, 2)]),
        ]
    return [("layout-2k", [(32, 2048, 0), (32, 2048, 1)]),
            ("layout-8k", [(32, 8192, 0), (32, 8192, 1)])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--loops", type=int, default=6)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    rank, cp = (int(os.environ[x]) for x in ("RANK", "WORLD_SIZE"))
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="gloo")
    stream = torch.npu.current_stream().npu_stream
    op = Operator(rank, cp, None, [0] * cp)
    run = ct.CDLL(args.driver).RunSwitches
    run.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(Call), ct.c_int, ct.c_int,
                    ct.c_int, ct.POINTER(ct.c_double)]
    log = Path(f"switch-{rank}.jsonl")
    for name, shapes in scenarios(cp):
        if args.only and name not in args.only:
            continue
        buffers, calls = [], (Call * len(shapes))()
        for j, (h, t, layout) in enumerate(shapes):
            n = t * cp
            cu = ([0, n], [0, n//16, 3*n//16, 13*n//16, n], [0, 127, n])[layout]
            edges = (ct.c_int64 * len(cu))(*cu)
            case = dict(cp=cp, heads=h, tokens=t, gate="G0", seed=413+j, cu_seqlens=cu)
            ins = g0_npu_inputs(case, rank)
            out = torch.empty((1, t, h, 128), dtype=torch.bfloat16, device="npu")
            buffers.append((edges, ins, out))
            calls[j].shape = Shape(h, t, len(cu), edges)
            calls[j].buffers[:] = [x.data_ptr() for x in (*ins, out)]
        torch.npu.synchronize()
        fingerprints = [digest(x) for _, x, _ in buffers]
        first = None
        for iteration in range(args.rounds + 1):
            loops = 1 if not iteration else args.loops
            times = (ct.c_double * 2)()
            dist.barrier()
            check(run(op.lib._handle, stream, calls, len(calls), loops,
                      int(name == "reuse" and iteration > 0), times))
            if iteration in (0, args.rounds):
                now = [digest([y]) for _, _, y in buffers]
                assert all(bool(torch.isfinite(y).all()) for _, _, y in buffers)
                assert first is None or first == now
                first = now
                torch.npu.synchronize()
            plan = [[c.info.route, c.info.helpers, c.info.local, c.info.local_bytes,
                     c.info.symmetric_bytes] for c in calls]
            row = dict(name=name, shapes=shapes, iteration=iteration, loops=loops, rank=rank,
                       e2e=times[0], submit=times[1], plan=plan, inputs=fingerprints, outputs=first)
            with log.open("a") as handle:
                print(json.dumps(row), file=handle)
        assert fingerprints == [digest(x) for _, x, _ in buffers]
        print("done", name, plan, flush=True)
    dist.barrier()
    op.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
