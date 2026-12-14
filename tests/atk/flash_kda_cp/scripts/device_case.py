# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Generate isolated direct-launch cases and report diagnostics without changing ATK criteria."""

import argparse
import math
from pathlib import Path

import torch

from _kda_cp_plan import build_plan
from reference import Inputs, recurrent, scan, transform

MAX_SEGMENTS = 64


def write_case(directory, plan, raw, heads, mode):
    directory.mkdir(parents=True, exist_ok=False)
    for rank, part in enumerate(plan.partitions):
        n = part.cu_seqlens[-1]
        if len(part.segments) > MAX_SEGMENTS:
            raise ValueError("direct launch supports at most 64 segments per rank")
        desc = torch.zeros(3 + MAX_SEGMENTS * 5, dtype=torch.int32)
        desc[:3] = torch.tensor([n, heads, len(part.segments)])
        indices = []
        for i, seg in enumerate(part.segments):
            chain = plan.chains[seg.seq]
            pos = seg.slot - chain[0].slot
            before = plan.rank_to_pe[chain[pos - 1].rank] if pos else -1
            after = plan.rank_to_pe[chain[pos + 1].rank] if pos + 1 < len(chain) else -1
            desc[3 + 5 * i:8 + 5 * i] = torch.tensor([
                seg.local_start, part.cu_seqlens[i + 1], before, after, int(i >= part.front_num_seqs)])
            indices.extend(range(seg.start, seg.stop))
        with (directory / f"input{plan.rank_to_pe[rank]}").open("wb") as f:
            f.write(desc.numpy().tobytes())
            for tensor in raw:
                local = tensor[indices].transpose(0, 1).contiguous()
                f.write(local.view(torch.int16).numpy().tobytes())
            f.write(bytes((-n * heads * 2) % 32))
            f.write(bytes(heads * 4))
            f.write(("external", "softplus", "safe").index(mode).to_bytes(4, "little"))


def read_case(directory, plan, heads):
    y = torch.empty(plan.boundaries[-1], heads, 128)
    entries, states = {}, {}
    for rank, part in enumerate(plan.partitions):
        data = bytearray((directory / f"output{plan.rank_to_pe[rank]}").read_bytes())
        count = part.cu_seqlens[-1] * heads * 128
        local = torch.frombuffer(data, dtype=torch.bfloat16, count=count).view(-1, heads, 128)
        initial, tail = torch.frombuffer(data, dtype=torch.float32, offset=2 * count).view(
            2, len(part.segments), heads, 128, 128)
        for i, seg in enumerate(part.segments):
            y[seg.start:seg.stop] = local[seg.local_start:part.cu_seqlens[i + 1]]
            entries[seg] = initial[i]
            states[seg] = tail[i]
    return y, entries, states


def report(name, actual, expected):
    diff = actual.double() - expected.double()
    if not torch.isfinite(diff).all():
        raise RuntimeError(f"{name} contains nonfinite values")
    print(f"{name} abs_max={diff.abs().max().item():.8g} "
          f"l2_diff={diff.norm().item():.8g} l2_ref={expected.double().norm().item():.8g}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("generate", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--world", type=int, default=2)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--layout", default="contiguous", choices=("contiguous", "zigzag"))
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gate", default="G0", choices=("G0", "G3", "G4", "G5", "G6", "G7", "G8"))
    parser.add_argument("--mode", default="safe", choices=("external", "softplus", "safe"))
    args = parser.parse_args()
    if not 1 <= args.heads <= 128 or not 1 <= args.tokens <= 16384:
        parser.error("unsupported direct launch shape")
    if args.mode != "safe" and args.gate != "G0":
        parser.error("retention distributions here are for safe gate")
    ranks = tuple(range(args.world))
    n = args.tokens * args.world
    edges = [0, n]
    if args.packed:
        width = max(1, args.tokens // 2)
        edges = sorted({0, width, n - width, n})
    plan = build_plan(edges, ranks[::-1] if args.reverse else ranks, layout=args.layout)
    shape = (n, args.heads, 128)
    torch.manual_seed(413)
    raw = Inputs(*(torch.randn(s, dtype=torch.bfloat16) for s in [shape] * 4 + [shape[:-1]]))
    if args.gate in ("G3", "G4", "G5", "G6", "G7"):
        retention = dict(G3=0.9, G4=0.99, G5=0.999, G6=0.9999, G7=0.9999)[args.gate]
        p = math.log(retention) / -5
        raw.gate[..., ::2 if args.gate == "G7" else 1] = math.log(p / (1 - p))
    elif args.gate == "G8":
        raw.gate[..., ::2] = -100
        raw.gate[..., 1::2] = 100
    if args.mode == "external":
        raw.gate.copy_(-torch.nn.functional.softplus(raw.gate.float()))
    if args.action == "generate":
        write_case(args.directory, plan, raw, args.heads, args.mode)
        return
    options = dict(normalize=True, sigmoid_beta=True, gate_mode=args.mode,
                   lower_bound=-5., a_log=torch.zeros(args.heads))
    y, initial, states = read_case(args.directory, plan, args.heads)
    exact, _, _ = recurrent(transform(raw, **options), edges)
    model, entries, tails = scan(transform(raw, mixed=True, **options), plan, "C0", mixed=True)
    torch.save(dict(out=y, fp64=exact, rounded=model, states=list(states.values()),
                    initial=list(initial.values()), expected_states=[tails[s] for s in states],
                    expected_initial=[entries[s] for s in initial]),
               args.directory / "diagnostics.pt")
    report("output_fp64", y, exact)
    report("output_rounded", y, model)
    if args.tokens == 100:
        report("boundary_99_100", y[99:101], exact[99:101])
    report("entries", torch.stack(list(initial.values())), torch.stack([entries[s] for s in initial]))
    report("tails", torch.stack(list(states.values())), torch.stack([tails[s] for s in states]))
    for chain in plan.chains:
        if torch.count_nonzero(initial[chain[0]]):
            raise AssertionError("a new sequence inherited a nonzero state")
        for left, right in zip(chain, chain[1:]):
            if not torch.equal(initial[right].view(torch.int32), states[left].view(torch.int32)):
                raise AssertionError(f"state handoff mismatch at token {right.start}")
    print("handoffs=exact resets=zero")


if __name__ == "__main__":
    main()
