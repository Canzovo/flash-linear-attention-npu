"""Profile the A2 P0 matrix in groups of equal head count (one torchrun per CP).

Use the corresponding reference and fused environments for the two commands:
  torchrun --standalone --nproc-per-node=2 relay_batch.py reference --cp 2 --heads 20 --out base
  torchrun --standalone --nproc-per-node=2 relay_batch.py fused --cp 2 --heads 20 --refs base --out trial
  python relay_batch_report.py --pair base trial --out results

By default the 420-case main matrix covers 2K/4K/8K. For the independent
140-case 16K collection, pass --matrix 16k to list, both runs and the report.
Use separate output directories for the two matrices.

Each head count gets a fresh msprof child and one SHMEM session per rank.
A common filesystem is needed for the run directories when using --nodes 2.
The CPU-only 'list' command previews the selection and output storage.
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import relay_case as single
from relay_profile import PHASES
from relay_report import matrix_index


MATRICES = {
    "main": ("matrix.csv", {2048, 4096, 8192}, 420),
    "16k": ("matrix_16k.csv", {16384}, 140),
}


def matrix(name="main"):
    source, tokens, total = MATRICES[name]
    rows = {row["case"]: row for nodes in (1, 2)
            for row in matrix_index("A2", nodes, files=(source,)).values()}
    if len(rows) != total or {row["tokens"] for row in rows.values()} != tokens:
        raise ValueError(f"unexpected A2 case count or lengths in {source}")
    return rows


def select(args):
    cases = list(matrix(getattr(args, "matrix", "main")).values())
    for key, values in (("nodes", args.nodes), ("cp", args.cp), ("hv", args.heads),
                        ("tokens", args.tokens), ("layout", args.layout), ("case", args.cases)):
        if values is None:
            continue
        wanted = set(str(values).split(","))
        missing = wanted - {str(row[key]) for row in cases}
        if missing:
            raise ValueError(f"unavailable {key} values {sorted(missing)} in selected A2 rows")
        cases = [row for row in cases if str(row[key]) in wanted]
    return sorted(cases, key=lambda c: (c["hv"], c["tokens"], c["layout"]))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False), file=f)


def folder(root, hv, rank):
    return root / f"h{hv}" / f"rank{rank}"


def profile(args, cases, rank):
    plan = dict(variant=args.variant, seed=args.seed, cases=[c["case"] for c in cases])
    # Preserve the original untagged plan format for main-matrix runs.
    if args.matrix != "main":
        plan["matrix"] = args.matrix
    if args.variant == "fused":
        ref = read_json(args.refs / "plan.json")
        if (ref["variant"] != "reference" or ref["seed"] != args.seed
                or ref.get("matrix", "main") != args.matrix
                or not set(plan["cases"]) <= set(ref["cases"]) <= matrix(args.matrix).keys()):
            raise ValueError("missing cases or incompatible reference plan")
    if rank == 0:
        args.out.mkdir(exist_ok=True, parents=True)
        write_json(args.out / "plan.json", plan)
    for hv in sorted({c["hv"] for c in cases}):
        directory = folder(args.out, hv, rank)
        directory.mkdir(parents=True, exist_ok=False)
        command = shlex.join([sys.executable, *sys.argv, "--worker", str(hv)])
        subprocess.run(["msprof", f"--output={directory / 'trace'}", f"--application={command}"],
                       check=True)
        # msprof may return success even when its application failed.
        if not (directory / "application.ok").is_file():
            raise RuntimeError(f"profiled child failed at H{hv} rank {rank}")


def make_inputs(torch, seed, hv, tokens, device):
    # Same distribution, device and seeding as relay_case. Compare all bytes
    # before the fused call, without persisting four full inputs per shape.
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    shape = (1, hv, tokens, 128)
    inputs = [torch.empty(size, device=device, dtype=torch.bfloat16).normal_()
              for size in [shape] * 4 + [shape[:-1]]]
    inputs.append(torch.zeros(hv, device=device, dtype=torch.float32))
    digest = sha256()
    for tensor in inputs:
        digest.update(memoryview(tensor.cpu().view(torch.uint8).numpy()).cast("B"))
    return inputs, digest.hexdigest()


def check_output(torch, cpu, reference, directory, name, row, previous):
    sha = single.digest(cpu)
    finite = all(bool(torch.isfinite(x).all()) for x in cpu.view(-1).split(1 << 20))
    row.update(sha256=sha, finite=finite, repeat_exact=None if previous is None else sha == previous)
    if reference is None:
        # Both phases point to the full tensor even when they are identical.
        if sha == previous:
            os.link(directory / f"{row['case']}-warmup.pt", directory / f"{name}.pt")
        else:
            torch.save(cpu, directory / f"{name}.pt")
    else:
        base = read_json(reference / f"{name}.json")
        expected = torch.load(reference / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)
        expected_sha = single.digest(expected)
        if expected_sha != base["sha256"]:
            raise ValueError(f"invalid saved reference for {name}")
        if expected.shape != cpu.shape or expected.dtype != cpu.dtype:
            raise ValueError(f"invalid output shape or dtype for {name}")
        finite = finite and base["finite"]
        row["finite"] = finite
        exact = sha == expected_sha
        # A matching output is already stored in the reference tree.
        rel, peak = (0.0, 0.0) if exact else (None, None)
        if not exact or not finite:
            torch.save(cpu, directory / f"{name}.pt")
            if finite:
                rel, peak = single.compare(cpu, expected)
        row.update(reference_sha256=expected_sha, exact=exact, rel_l2=rel, max_abs=peak)
    write_json(directory / f"{name}.json", row)
    print(f"{name} rank={row['rank']} finite={finite} exact={row.get('exact')}", flush=True)
    return sha


def run_case(torch, dist, args, case, rank, session, marker):
    hv, tokens, world = case["hv"], case["tokens"], case["cp"]
    directory = folder(args.out, hv, rank)
    reference = None if session is None else folder(args.refs, hv, rank)
    seed = args.seed + rank
    edges = list(map(int, case["cu"].split()))
    inputs, digest = make_inputs(torch, seed, hv, tokens, marker.device)
    meta = dict(case=case["case"], edges=edges, seed=seed, rank=rank, input_sha256=digest)
    if session is None:
        local = single.partition(edges, rank, tokens)

        def invoke():
            return single.reference(inputs, rank, world, local)
    else:
        from fla_npu.cp import build_flash_kda_cp_context, flash_kda_cp

        failure = None
        try:
            for phase in PHASES:
                saved = read_json(reference / f"{case['case']}-{phase}.json")
                if (any(saved[k] != v for k, v in meta.items()) or saved["variant"] != "reference"
                        or saved["phase"] != phase):
                    raise ValueError(f"reference input or metadata mismatch for {case['case']} {phase}")
        except Exception as exc:
            failure = exc
        if single.group_status(int(failure is not None)):
            raise ValueError(f"reference validation failed for {case['case']} on at least one rank") from failure
        ctx = build_flash_kda_cp_context(edges, session=session)

        def invoke():
            return flash_kda_cp(*inputs[:5], A_log=inputs[5], cp_context=ctx, layout="BNSD",
                                safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
                                use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                                scale=128**-0.5).out

    previous = None
    for phase in PHASES:
        name = f"{case['case']}-{phase}"
        dist.barrier()
        torch.npu.synchronize()
        with single.watchdog(args.timeout):
            # Named device tasks delimit exactly one invocation. Keep allocation,
            # host copies, the rank barrier and validation outside the interval.
            marker.sin_()
            out = invoke()
            marker.cos_()
            torch.npu.synchronize()
        # A rank must not leave SHMEM while its peers enter the next barrier.
        # Keep both samples for numerical failures. The report rejects the
        # affected case and retains all subsequent measurements in the batch.
        failure = None
        try:
            cpu = out.cpu().contiguous()
            if tuple(cpu.shape) != (1, tokens, hv, 128) or cpu.dtype != torch.bfloat16:
                raise ValueError(f"unexpected output {cpu.shape} {cpu.dtype}")
            row = dict(meta, phase=phase, variant=args.variant)
            previous = check_output(torch, cpu, reference, directory, name, row, previous)
            code = 2 if not row["finite"] else int(not row.get("exact", True) or row["repeat_exact"] is False)
        except Exception as exc:
            failure = exc
            code = 3
        status = single.group_status(code)
        if status == 3:
            raise RuntimeError(f"output validation failed for {name} on at least one rank") from failure
        if status and rank == 0:
            print(f"{name} accuracy failed on at least one rank (code={status})", flush=True)
        del out, cpu


def worker(args, cases, rank):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    single.torch, single.dist = torch, dist
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    base = args.variant == "reference"
    timeout = timedelta(seconds=max(args.timeout, 180))
    # All profiled children share the torchrun store. Separate rendezvous keys
    # across subprocesses to prevent reconnecting to a previous process group.
    store, _, world = next(dist.rendezvous("env://", timeout=timeout))
    dist.init_process_group("hccl", timeout=timeout, rank=rank,
                            world_size=world, store=dist.PrefixStore(f"batch-h{args.worker}", store))
    try:
        cm = nullcontext()
        if not base:
            from fla_npu.cp import create_flash_kda_cp_session

            cm = create_flash_kda_cp_session(cp_group=None, num_heads=args.worker)
        with torch.no_grad(), cm as session:
            marker = torch.ones(64, device="npu", dtype=torch.float32)
            for case in cases:
                if case["hv"] == args.worker:
                    run_case(torch, dist, args, case, rank, session, marker)
    finally:
        dist.destroy_process_group()
    (folder(args.out, args.worker, rank) / "application.ok").touch(exist_ok=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variant", choices=("list", "reference", "fused"))
    p.add_argument("--matrix", choices=MATRICES, default="main")
    p.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    p.add_argument("--cp", type=int, choices=(2, 4, 8, 16), default=os.getenv("WORLD_SIZE"))
    p.add_argument("--heads", "--hv", help="comma-separated head counts")
    p.add_argument("--tokens", help="comma-separated local token counts")
    p.add_argument("--layout", help="dense, packed or both (comma-separated)")
    p.add_argument("--cases", help="comma-separated matrix case IDs")
    p.add_argument("--seed", type=int, default=413)
    p.add_argument("--timeout", type=int, default=60, help="seconds per invocation")
    p.add_argument("--out", type=Path, help="fresh profiling directory")
    p.add_argument("--refs", type=Path, help="reference profiling directory for fused")
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    cases = select(args)
    if args.variant == "list":
        size = sum(c["cp"] * c["tokens"] * c["hv"] * 128 * 2 for c in cases)
        print(*(c["case"] for c in cases), sep="\n")
        print(f"{len(cases)} cases, one phase of outputs {size / (1 << 30):.3f} GiB")
        return
    if (args.cp != int(os.getenv("WORLD_SIZE", "0")) or args.cp != args.nodes * int(os.environ["LOCAL_WORLD_SIZE"])
            or args.nodes != int(os.environ["GROUP_WORLD_SIZE"])):
        p.error("torchrun topology must match --cp and --nodes")
    if args.timeout < 1 or args.out is None or (args.variant == "fused") != bool(args.refs):
        p.error("use --out, positive --timeout and --refs only for fused")
    rank = int(os.environ["RANK"])
    if args.worker is None:
        profile(args, cases, rank)
    else:
        worker(args, cases, rank)


if __name__ == "__main__":
    main()
