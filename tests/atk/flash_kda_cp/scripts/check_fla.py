# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Run the pinned FLA implementation directly, outside the product wrapper."""

import argparse
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from fla.ops.cp.context import get_cp_cu_seqlens
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

from _kda_cp_plan import build_plan
from reference import Inputs, recurrent, transform


def check_metadata():
    checked = 0
    for size in (2, 4, 8, 16, 32, 64, 128):
        for layout in ("contiguous", "zigzag"):
            total = 200 * size
            for edges in ([0, total], [0, 63, 64, 99, 200, total - 1, total]):
                cu = torch.tensor(edges, dtype=torch.int64)
                plan = build_plan(edges, range(size), layout=layout)
                for rank, part in enumerate(plan.partitions):
                    ctx = get_cp_cu_seqlens(cu, world_size=size, rank=rank, layout=layout)
                    assert tuple(ctx.cu_seqlens_cpu.tolist()) == part.cu_seqlens
                    if layout == "zigzag":
                        assert ctx.front_num_seqs == part.front_num_seqs
                        assert ctx.pre_num_ranks_by_part == part.pre_num_ranks
                        assert ctx.post_num_ranks_by_part == part.post_num_ranks
                    else:
                        assert (ctx.pre_num_ranks,) == part.pre_num_ranks
                        assert (ctx.post_num_ranks,) == part.post_num_ranks
                    checked += 1
    print(f"FLA metadata matches: {checked}")


def check_recurrence(dest):
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(413)
    shape = (200, 1, 128)
    raw = Inputs(*(torch.randn(s, dtype=torch.bfloat16) for s in [shape] * 4 + [shape[:-1]]))
    for mode in ("safe", "softplus"):
        bound = -5. if mode == "safe" else None
        x = transform(raw, normalize=True, sigmoid_beta=True, gate_mode=mode,
                      lower_bound=bound, a_log=torch.zeros(1))
        expected, _, states = recurrent(x, (0, 200))
        out, tail = fused_recurrent_kda_fwd(
            *(t[None].npu() for t in raw), A_log=torch.zeros(1).npu(),
            output_final_state=True, inplace_final_state=False,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, lower_bound=bound)
        torch.npu.synchronize()
        for name, got, want in (("out", out.cpu()[0], expected), ("tail", tail.cpu(), states)):
            torch.save(got, dest / f"{mode}_{name}_triton_413.pt")
            torch.save(want, dest / f"{mode}_{name}_fp64_413.pt")
            err = (got.double() - want).abs()
            assert torch.isfinite(err).all()
            print(f"{mode} {name} abs_max={err.max().item():.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    check_metadata()
    check_recurrence(args.dest)
