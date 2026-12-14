"""Direct single-node SHMEM KDA latency and staggered launch tests.

Use the existing tests directory on PYTHONPATH. Run in a fresh torchrun job for
each implementation. Compare both jobs with direct_report.py before reporting.
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import os
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
import sys
import time

import node_main
import relay_batch as batch
import relay_case as single


def plan(n, suite):
    rows = [c for group, c in node_main.cases(n) if group == ("16k" if suite == "16k" else "main")]
    if suite == "smoke":
        rows = rows[:2]
    if suite == "stagger":
        rows = [r for r in rows if r["hv"] in (20, 56)]
    jobs = []
    for i, row in enumerate(rows):
        edges = list(map(int, row["cu"].split()))
        job = {key: row[key] for key in ("case", "cp", "hv", "layout", "tokens")}
        job.update(edges=edges, seed=413, lag_rank=-1, lag_us=0)
        if suite == "stagger":
            # Rotate first, interior and tail. CP2 only has two endpoints.
            pos = (i // 2) % 3
            who = (0, n // 2, n - 1)[pos] if n > 2 else (i // 2 + i % 2) % 2
            lag = (1000, 8000, 25000)[(pos + i % 2 + i // 6) % 3]
            job.update(seed=733 + i * 13, lag_rank=who, lag_us=lag)
        jobs.append(job)
    return jobs


def call_direct(inputs, ctx):
    from fla_npu.cp import flash_kda_cp
    return flash_kda_cp(*inputs[:5], A_log=inputs[5], cp_context=ctx,
                        layout="BNSD", safe_gate=True, lower_bound=-5.0,
                        use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                        use_beta_sigmoid_in_kernel=True, scale=128**-0.5).out


def validate(torch, output, job):
    expected = (1, job["tokens"], job["hv"], 128)
    if tuple(output.shape) != expected or output.dtype != torch.bfloat16:
        raise RuntimeError("unexpected output metadata")
    cpu = output.cpu().contiguous()
    sha = single.digest(cpu)
    finite = all(bool(torch.isfinite(x).all()) for x in cpu.view(-1).split(1 << 20))
    return sha, finite


def run_pair(torch, marker, job, ctx, rank, fused, inputs):
    if fused:
        # The application binds the public entry once, before warmup.
        # Both invocations still pass the live tensors and all options.
        from fla_npu.cp import flash_kda_cp
        q, k, v, g, beta, a_log = inputs
        def invoke():
            return flash_kda_cp(q, k, v, g, beta, A_log=a_log, cp_context=ctx,
                                layout="BNSD", safe_gate=True, lower_bound=-5.0,
                                use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                                use_beta_sigmoid_in_kernel=True, scale=128**-0.5).out
    else:
        def invoke():
            return single.reference(inputs, rank, job["cp"], ctx)

    with single.watchdog(90):
        # Device markers are OUTSIDE the host range. The second Sin is already
        # complete at entry. No post-warmup validation or collective rendezvous.
        marker.sin_()
        warm = invoke()
        marker.cos_()
        marker.sin_()
        torch.npu.synchronize()
        if rank == job["lag_rank"]:
            time.sleep(job["lag_us"] / 1_000_000)
        # Same-thread msprof interval between the two sync returns. It
        # includes the injected sleep only in the separate stagger suite.
        out = invoke()
        torch.npu.synchronize()
        marker.cos_()

    return warm, out


def check_pair(torch, job, rank, folder, digest, warm, out):
    name = job["case"]
    warm_sha, warm_ok = validate(torch, warm, job)
    sha, ok = validate(torch, out, job)
    good = warm_ok and ok and warm_sha == sha
    if not good:
        torch.save((warm.cpu(), out.cpu()), folder / (name + ".pt"))
    result = dict(case=name, rank=rank, input_sha256=digest, warm_sha256=warm_sha,
                  sha256=sha, finite=warm_ok and ok, repeat_exact=warm_sha == sha)
    batch.write_json(folder / (name + ".json"), result)
    print(name, rank, good, flush=True)


def prepare_fixture(torch, job, rank, device):
    # Same distribution, layout and rank-local seeds as batch.make_inputs.
    # Keep tensor generation on the NPU. Hash the actual bytes after all calls.
    seed = job["seed"] + rank
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    shape = (1, job["hv"], job["tokens"], 128)
    data = [torch.empty(size, dtype=torch.bfloat16, device=device).normal_()
            for size in [shape] * 4 + [shape[:-1]]]
    data.append(torch.zeros(job["hv"], dtype=torch.float32, device=device))
    return data


def fixture_digest(torch, data):
    h = sha256()
    for x in data:
        h.update(memoryview(x.cpu().view(torch.uint8).numpy()).cast("B"))
    return h.hexdigest()


def enqueue_producers(torch, marker, subset, rank, warm_allocator):
    # At most one fixture per input shape for this head count. No production
    # workspace or per-invocation synchronization is added by the test.
    inputs = {}
    for job in subset:
        key = job["seed"], job["hv"], job["tokens"]
        if key not in inputs:
            inputs[key] = prepare_fixture(torch, job, rank, marker.device)
    if warm_allocator:
        # Reserve only the application's live result volume with the normal
        # caching allocator. Both paths still allocate all real results in forward.
        capacity = [torch.empty((1, j["tokens"], j["hv"], 128), device=marker.device,
                                dtype=torch.bfloat16)
                    for j in subset for _ in range(2)]
        del capacity
    return inputs


def run_prepared(torch, marker, subset, contexts, rank, fused, folder, inputs):
    pending = []
    for job, ctx in zip(subset, contexts):
        key = job["seed"], job["hv"], job["tokens"]
        warm, out = run_pair(torch, marker, job, ctx, rank, fused, inputs[key])
        pending.append((job, key, warm, out))
    digests = {key: fixture_digest(torch, data) for key, data in inputs.items()}
    for job, key, warm, out in pending:
        check_pair(torch, job, rank, folder, digests[key], warm, out)


def run_group(args, jobs, rank, folder):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    fused = args.variant == "fused"
    single.torch, single.dist = torch, dist
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    # Gloo handles session setup/teardown and partition validation on CPU.
    # Only the three-stage baseline uses HCCL for its actual FP32 AllGather.
    dist.init_process_group("gloo" if fused else "hccl", timeout=timedelta(seconds=360))
    try:
        if fused:
            from fla_npu.cp import _window_session as create_flash_kda_cp_session, _bind_window_context
        with torch.no_grad():
            marker = torch.ones(64, device="npu", dtype=torch.float32)
            if args.init_markers:
                # Load the two instrumentation operators once, outside any
                # session. Neither implementation is invoked by this pair.
                marker.sin_()
                marker.cos_()
                torch.npu.synchronize()
                marker.fill_(1.0)
            capacity = max(j["hv"] for j in jobs)
            cm = create_flash_kda_cp_session(cp_group=None, num_heads=capacity) if fused else nullcontext()
            with cm as session:
                expected_epoch = 0
                for hv in sorted({x["hv"] for x in jobs}):
                    subset = [job for job in jobs if job["hv"] == hv]
                    if fused:
                        if session.mode != 5 or session.engine != 1 or session.cross_node:
                            raise RuntimeError("direct local SHMEM route required")
                        # Overlap existing CPU-side partition validation with the local
                        # input producer. No extra collective, marker, sleep or stream sync.
                        if args.prepared:
                            fixtures = enqueue_producers(torch, marker, subset, rank, args.warm_allocator)
                        contexts = [_bind_window_context(j["edges"], session=session, heads=hv) for j in subset]
                    else:
                        contexts = [single.partition(j["edges"], rank, j["tokens"]) for j in subset]
                    if args.prepared:
                        if not fused:
                            fixtures = enqueue_producers(torch, marker, subset, rank, args.warm_allocator)
                        run_prepared(torch, marker, subset, contexts, rank, fused, folder, fixtures)
                        del fixtures
                    else:
                        for job, ctx in zip(subset, contexts):
                            inputs, digest = batch.make_inputs(torch, job["seed"] + rank, hv,
                                                               job["tokens"], marker.device)
                            warm, out = run_pair(torch, marker, job, ctx, rank, fused, inputs)
                            check_pair(torch, job, rank, folder, digest, warm, out)
                            del inputs, warm, out
                    expected_epoch += 2 * len(subset)
                    if fused and (session.epoch != expected_epoch or session.num_heads != capacity
                                  or any(c._heads != hv or c.session is not session for c in contexts)):
                        raise RuntimeError("bad active capacity or forward epoch")
                    del contexts
            # Publication still requires successful native completion at close.
            if fused:
                print("shared window closed", rank, capacity, expected_epoch, flush=True)
            torch.npu.synchronize()
    finally:
        dist.destroy_process_group()
    (folder / "complete.ok").touch(exist_ok=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=("reference", "fused"))
    p.add_argument("--suite", choices=("smoke", "main", "stagger", "16k"), default="main")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--prepared", action="store_true", help="defer CPU checks until the end of each HV batch")
    p.add_argument("--warm-allocator", action="store_true",
                   help="prime live output capacity on both paths, keep output allocations in forward")
    p.add_argument("--init-markers", action="store_true")
    args = p.parse_args()
    if args.warm_allocator and not args.prepared:
        p.error("--warm-allocator requires --prepared")
    n, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    if n not in (2, 4, 8) or int(os.environ["LOCAL_WORLD_SIZE"]) != n:
        raise ValueError("expected a single node with CP2, CP4 or CP8")
    jobs = plan(n, args.suite)
    folder = args.out / f"rank{rank}"
    if args.worker:
        run_group(args, jobs, rank, folder)
        return
    folder.mkdir(parents=True, exist_ok=False)
    if rank == 0:
        meta = dict(variant=args.variant, suite=args.suite, jobs=jobs)
        if args.prepared:
            meta["prepared"] = True
        if args.init_markers:
            meta["init_markers"] = True
        if args.warm_allocator:
            meta["warm_allocator"] = True
        batch.write_json(args.out / "plan.json", meta)
    command = shlex.join([sys.executable, "-B", *sys.argv, "--worker"])
    subprocess.run(["msprof", f"--output={folder / 'trace'}",
                    f"--application={command}"], check=True)
    if not (folder / "complete.ok").is_file():
        raise RuntimeError("worker failed")


if __name__ == "__main__":
    main()
