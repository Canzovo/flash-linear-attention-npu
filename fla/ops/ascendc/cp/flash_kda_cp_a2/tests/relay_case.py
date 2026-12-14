"""Compare one CP shape with torchrun, once for reference and once for fused.

Use --refs to share saved inputs and outputs and --out to retain each run.
Add --profile to put each rank's msprof trace under its own directory.
The comparison reports differences. Only --require-exact enforces bit equality.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from contextlib import contextmanager
from datetime import timedelta


def boundaries(tokens, world, layout, cu):
    total = tokens * world
    if layout == "dense":
        if cu is not None:
            raise ValueError("--cu-seqlens requires --layout packed")
        return [0, total]
    if cu is None:
        # Short local sequences at the ends surround a sequence spanning all ranks.
        edges = [0, tokens // 2, total - tokens // 2, total]
    else:
        edges = [int(value) for value in cu.split(",")]
    if (len(edges) < 3 or edges[0] != 0 or edges[-1] != total
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError("packed boundaries must increase from 0 to tokens * world_size")
    return edges


def partition(edges, rank, tokens):
    start, stop = rank * tokens, (rank + 1) * tokens
    cu = [0] + [x - start for x in edges if start < x < stop] + [tokens]
    pre = rank - max(x for x in edges if x <= start) // tokens
    post = (min(x for x in edges if x >= stop) - 1) // tokens - rank
    return cu, pre, post


@contextmanager
def watchdog(seconds):
    # SIGALRM also interrupts a native call stalled inside stream synchronization.
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def digest(tensor):
    data = tensor.contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def input_data(args, case, device):
    path = args.refs / f"inputs-rank{case['rank']}.pt"
    if args.variant == "reference":
        torch.manual_seed(case["seed"])
        torch.npu.manual_seed(case["seed"])
        shape = (1, args.hv, args.tokens, 128)
        inputs = [torch.empty(size, device=device, dtype=torch.bfloat16).normal_()
                  for size in [shape] * 4 + [shape[:-1]]]
        inputs.append(torch.zeros(args.hv, device=device, dtype=torch.float32))
        torch.save({"case": case, "tensors": [x.cpu() for x in inputs]}, path)
        return inputs
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if case != saved["case"]:
        raise ValueError(f"reference metadata mismatch: {saved['case']} vs {case}")
    return [x.to(device) for x in saved["tensors"]]


def reference(inputs, rank, world, local):
    from fla_npu.ops import ascendc as ops

    q, k, v, g, beta, alpha = inputs
    heads = q.shape[1]
    cu, pre, post = local
    gk, aqk, _, w, u, _, kg, qs, *_ = ops.chunk_kda_fwd_prepare(
        q, k, v, g, beta, 128**-0.5, layout="BNSD", cu_seqlens=cu,
        backward_mode="forward", safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
        A_log=alpha, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_exp2=True)
    summary = torch.zeros(heads, 128, 256, dtype=torch.float32, device=q.device)
    if post:
        summary = ops.pre_process_fwd_kernel_merged(
            kg, w, u, gk=gk, cu_seqlens=cu[-2:], chunk_size=64)[0]
    packets = [torch.empty_like(summary) for _ in range(world)]
    dist.all_gather(packets, summary.contiguous())
    initial = torch.zeros(len(cu) - 1, heads, 128, 128, dtype=torch.float32, device=q.device)
    if pre:
        ops.merge_fwd_bwd_kernel(initial[0], torch.stack(packets), pre, rank,
                                 forward=True, state_v_first=False)
    h, vn, _ = ops.chunk_fwd_h(kg, w, u, gk=gk, initial_state=initial, cu_seqlens=cu,
                               save_new_value=True, output_final_state=False, use_exp2=True)
    return ops.chunk_kda_fwd_finalize(qs, aqk, vn, h, cu_seqlens=cu, output_layout="BSND")


def compare(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("mismatched output shape or dtype")
    delta2 = norm2 = peak = 0.0
    for x, y in zip(actual.flatten().split(1 << 20), expected.flatten().split(1 << 20)):
        y = y.double()
        delta = x.double() - y
        delta2 += torch.dot(delta, delta).item()
        norm2 += torch.dot(y, y).item()
        peak = max(peak, delta.abs().max().item())
    relative = (delta2 / norm2) ** 0.5 if norm2 else (0.0 if not delta2 else None)
    return relative, peak


def group_status(code):
    """Collect a verdict only outside measured intervals, after saving rank outputs."""
    status = torch.tensor([code], device="npu", dtype=torch.int32)
    dist.all_reduce(status, op=dist.ReduceOp.MAX)
    return int(status.item())


def run_pair(args, case, invoke):
    rank = case["rank"]
    previous = None
    rows = []
    for phase in ("warmup", "measured"):
        print(f"rank={rank} {phase} launch", flush=True)
        dist.barrier()
        torch.npu.synchronize()
        with watchdog(args.timeout):
            out = invoke()
            torch.npu.synchronize()
        cpu = out.cpu().contiguous()
        if tuple(cpu.shape) != (1, args.tokens, args.hv, 128) or cpu.dtype != torch.bfloat16:
            raise ValueError(f"unexpected output {cpu.shape} {cpu.dtype}")
        name = f"{phase}-rank{rank}.pt"
        sha = digest(cpu)
        finite = torch.isfinite(cpu).all().item()
        row = dict(case, phase=phase, variant=args.variant, sha256=sha, finite=finite,
                   repeat_exact=None if not previous else sha == previous)
        if args.variant == "reference":
            torch.save(cpu, args.refs / name)
        else:
            expected = torch.load(args.refs / name, map_location="cpu", weights_only=True)
            expected_sha = digest(expected)
            exact = sha == expected_sha
            if not exact or not finite:
                torch.save(cpu, args.out / f"fused-{name}")
            finite = finite and torch.isfinite(expected).all().item()
            rel, peak = compare(cpu, expected) if finite else (None, None)
            row.update(reference_sha256=expected_sha, exact=exact, finite=finite,
                       rel_l2=rel, max_abs=peak)
        previous = sha
        rows.append(row)
        text = json.dumps(row, sort_keys=True, allow_nan=False)
        (args.out / f"{args.variant}-{phase}-rank{rank}.json").write_text(text + "\n")
        print(text, flush=True)
    code = max(2 if not x["finite"] else int(not x.get("exact", True)) for x in rows)
    status = group_status(code)
    if status == 2:
        raise ValueError("non-finite output or reference on at least one rank")
    if args.require_exact and status:
        raise AssertionError("output differs from saved reference on at least one rank")


def main(args):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world not in (2, 4, 8) or args.hv not in (20, 28, 32, 40, 56, 60, 64, 80, 84, 96) or args.tokens < 1 or args.timeout < 1:
        raise ValueError("expected CP2/4/8 and an approved HV in the single-host matrix with positive tokens and timeout")
    edges = boundaries(args.tokens, world, args.layout, args.cu_seqlens)
    local = partition(edges, rank, args.tokens)
    case = dict(rank=rank, cp=world, hv=args.hv, tokens=args.tokens, layout=args.layout,
                edges=edges, seed=args.seed + rank)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    base = args.variant == "reference"
    dist.init_process_group("hccl", timeout=timedelta(seconds=args.timeout))
    try:
        if base:
            args.refs.mkdir(parents=True, exist_ok=True)
        inputs = input_data(args, case, torch.device("npu", torch.npu.current_device()))
        if base:
            run_pair(args, case, lambda: reference(inputs, rank, world, local))
        else:
            from fla_npu.cp import build_flash_kda_cp_context, create_flash_kda_cp_session, flash_kda_cp

            with create_flash_kda_cp_session(cp_group=None, num_heads=args.hv) as session:
                ctx = build_flash_kda_cp_context(edges, session=session)
                run_pair(args, case, lambda: flash_kda_cp(
                    *inputs[:5], A_log=inputs[5], cp_context=ctx, layout="BNSD", safe_gate=True,
                    lower_bound=-5.0, use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True, scale=128**-0.5).out)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("reference", "fused"))
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hv", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=2048, help="tokens per rank")
    parser.add_argument("--layout", choices=("dense", "packed"), default="dense")
    parser.add_argument("--cu-seqlens", help="comma-separated global boundaries including 0")
    parser.add_argument("--seed", type=int, default=413)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--profile", action="store_true")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    if options.profile:
        directory = options.out.resolve() / f"rank{os.environ['RANK']}"
        if directory.exists():
            raise FileExistsError(f"use a fresh --out for profiling: {directory}")
        command = shlex.join([sys.executable, *[s for s in sys.argv if s != "--profile"]])
        # msprof can return zero even when the child failed during HCCL setup.
        marker = directory / "application.ok"
        environment = dict(os.environ, RELAY_PROFILE_MARKER=str(marker))
        subprocess.run(["msprof", f"--output={directory}", f"--application={command}"],
                       env=environment, check=True)
        if not marker.is_file():
            raise RuntimeError("profiled application did not finish successfully")
        sys.exit(0)

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    with torch.no_grad():
        main(options)
    if "RELAY_PROFILE_MARKER" in os.environ:
        Path(os.environ["RELAY_PROFILE_MARKER"]).touch()
