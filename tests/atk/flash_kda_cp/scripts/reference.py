# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""CPU oracles. All tensors here use global TND order and K-first states."""

from dataclasses import dataclass
from typing import NamedTuple

import torch


class Inputs(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    beta: torch.Tensor


def transform(raw, *, normalize=False, sigmoid_beta=False, gate_mode="external",
              a_log=None, dt_bias=None, lower_bound=None, mixed=False):
    q, k, v, g, beta = raw
    if any(x.device.type != "cpu" for x in raw):
        raise ValueError("CPU reference requires CPU inputs")
    if q.ndim != 3 or q.shape[-1] != 128 or not q.shape[0] or not 1 <= q.size(1) <= 128:
        raise ValueError("expected TND with K=V=128")
    if any(x.shape != q.shape for x in (k, v, g)) or beta.shape != q.shape[:-1]:
        raise ValueError("mismatched KDA tensors")
    dtype = torch.float32 if mixed else torch.float64
    q, k, v, g, beta = (x.to(dtype) for x in raw)
    if normalize:
        def norm(x):
            return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        q, k = norm(q), norm(k)
    if sigmoid_beta:
        beta = beta.sigmoid()
    if gate_mode != "external":
        heads = g.size(1)
        if dt_bias is not None:
            if dt_bias.shape not in ((heads, 128), (heads * 128,)):
                raise ValueError("invalid dt_bias")
            g = g + dt_bias.to(dtype).view(heads, 128)
        if a_log is None:
            if gate_mode != "safe":
                raise ValueError("softplus requires A_log")
            a_log = g.new_zeros(heads)
        if a_log.shape != (heads,):
            raise ValueError("invalid A_log")
        a = a_log.to(dtype).view(1, heads, 1)
        if gate_mode == "safe":
            if lower_bound is None or not -5 <= lower_bound < 0:
                raise ValueError("safe gate requires lower_bound in [-5,0)")
            # Keep the zero argument well defined even when exp(A_log) overflows.
            z = torch.where(g == 0, 0., (a + g.abs().log()).exp().copysign(g))
            g = lower_bound * z.sigmoid()
        elif gate_mode == "softplus":
            soft = g.clamp_min(0) + (-g.abs()).exp().log1p()
            g = -(a + torch.where(g < -40, g, soft.log())).exp()
        else:
            raise ValueError("unknown gate mode")
    if mixed:
        q, k, v = (x.bfloat16().float() for x in (q, k, v))
    return Inputs(q, k, v, g, beta)


def recurrent(x, edges, *, capture=(), scale=128**-0.5):
    """Independent untiled FP64 recurrence. Capture states immediately before token t."""
    q, k, v, g, beta = (t.double() for t in x)
    if edges[0] != 0 or edges[-1] != len(v):
        raise ValueError("invalid global boundaries")
    output = torch.empty_like(v)
    checkpoints, finals = {}, []
    wanted = set(capture)
    for start, end in zip(edges, edges[1:]):
        state = q.new_zeros(q.size(1), 128, 128)
        for i in range(start, end):
            if i in wanted:
                checkpoints[i] = state.clone()
            state = state * g[i].exp().unsqueeze(-1)
            delta = v[i] - (state * k[i].unsqueeze(-1)).sum(1)
            state = state + k[i].unsqueeze(-1) * (beta[i, :, None] * delta).unsqueeze(1)
            output[i] = (state * q[i].unsqueeze(-1)).sum(1) * scale
        finals.append(state)
    return output, checkpoints, torch.stack(finals)


@dataclass(frozen=True)
class Block:
    w: torch.Tensor
    u: torch.Tensor
    kg: torch.Tensor
    qg: torch.Tensor
    aqk: torch.Tensor
    decay: torch.Tensor
    mixed: bool

    def step(self, h):
        store = _round if self.mixed else _identity
        snapshot = store(h)
        x = store(self.u - self.w @ snapshot)
        out = store(self.qg @ snapshot + self.aqk @ x)
        return self.decay * h + self.kg.mT @ x, out

    def advance_a(self, a, *, bf16_summary=False):
        if self.mixed and bf16_summary:
            t1 = self.w @ _round(a)
            return self.decay * a - self.kg.mT @ _round(t1)
        return self.decay * a - self.kg.mT @ (self.w @ a)


def _round(x):
    return x.bfloat16().float()


def _identity(x):
    return x


def prepare(x, start, stop, head, *, mixed, scale):
    """Compute one head and only the valid rows. Avoid exp(prefix) / exp(prefix)."""
    q, k, v, g, b = (t[start:stop, head] for t in x)
    n = stop - start
    if not 1 <= n <= 64:
        raise ValueError("invalid chunk")
    store = _round if mixed else _identity
    i = torch.arange(n)
    # For each column j, accumulate g[j+1:i+1] directly. This also handles -inf.
    past = i[:, None] > i[None, :]
    lag = torch.where(past[..., None], g[:, None], 0.).cumsum(0).exp()
    keys = lag * k[None]
    kk = (keys * k[:, None]).sum(-1).tril(-1)
    qk = (keys * q[:, None]).sum(-1).tril()
    identity = torch.eye(n, dtype=k.dtype)
    inverse = store(torch.linalg.solve_triangular(
        identity + b[:, None] * kk, identity, upper=False, unitriangular=True))
    prefix = g.cumsum(0).exp()
    w = store(inverse @ store(b[:, None] * k * prefix))
    u = store(inverse @ store(b[:, None] * v))
    return Block(w, u, store(k * lag[-1]), store(q * prefix * scale),
                 store(qk * scale), prefix[-1, :, None], mixed)


def summarize(blocks, zero, *, bf16_summary=False):
    a = torch.eye(128, dtype=zero.dtype)
    b = zero
    for block in blocks:
        a = block.advance_a(a, bf16_summary=bf16_summary)
        b, _ = block.step(b)
    return torch.cat((b, a), dim=1)


def apply(summary, state):
    return summary[:, 128:] @ state + summary[:, :128]


def compose(left, right):
    """Concatenation in chronological order. hm is [B | A]."""
    merged = right[:, 128:] @ left
    merged[:, :128] += right[:, :128]
    return merged


def doubling(summaries, initial):
    inclusive = list(summaries)
    distance = 1
    while distance < len(inclusive):
        previous = inclusive
        inclusive = previous[:distance] + [
            compose(previous[i - distance], previous[i]) for i in range(distance, len(previous))]
        distance *= 2
    return [initial] + [apply(prefix, initial) for prefix in inclusive[:-1]]


def hierarchical(groups, summaries, initial):
    """Build a separate ordered reduction tree for each contiguous host run."""
    def up(leaves):
        if len(leaves) == 1:
            return summaries[leaves[0]], leaves[0], None
        split = 1 << ((len(leaves) - 1).bit_length() - 1)
        left, right = up(leaves[:split]), up(leaves[split:])
        return compose(left[0], right[0]), left, right

    def down(node, state):
        _, left, right = node
        if right is None:
            entries[left] = state
            return
        down(left, state)
        down(right, apply(left[0], state))

    trees = [up(group) for group in groups]
    entries = {}
    for tree, h in zip(trees, doubling([t[0] for t in trees], initial)):
        down(tree, h)
    return entries


def scan(x, plan, strategy, *, mixed=False, quarter=2, scale=128**-0.5, bf16_summary=False):
    """Return global output and every segment's actual entry and exit."""
    if strategy not in ("C0", "C1", "C2", "C3") or quarter not in range(5):
        raise ValueError("invalid scan policy")
    if x.q.dtype != (torch.float32 if mixed else torch.float64) or len(x.q) != plan.boundaries[-1]:
        raise ValueError("incompatible inputs and plan")
    output = torch.empty_like(x.v)
    entries, exits = {}, {}
    for seq, chain in enumerate(plan.chains):
        for seg in chain:
            entries[seg] = x.q.new_empty(x.q.size(1), 128, 128)
            exits[seg] = torch.empty_like(entries[seg])
        for head in range(x.q.size(1)):
            blocks = {seg: [prepare(x, t, min(t + 64, seg.stop), head, mixed=mixed, scale=scale)
                            for t in range(seg.start, seg.stop, 64)] for seg in chain}
            zero = x.q.new_zeros(128, 128)
            incoming = {}
            if strategy in ("C2", "C3") and len(chain) > 1:
                hm = {seg: summarize(blocks[seg], zero, bf16_summary=bf16_summary) for seg in chain}
                if strategy == "C2":
                    incoming = hierarchical(plan.groups[seq], hm, zero)
                else:
                    incoming = dict(zip(chain, doubling(list(hm.values()), zero)))
            state = zero
            for seg in chain:
                h = incoming.get(seg, state)
                entries[seg][head] = h
                interior = seg != chain[0] and seg != chain[-1]
                cut = seg.chunks * quarter // 4 if strategy == "C1" and interior else 0
                prefix = blocks[seg][:cut]
                state = apply(summarize(prefix, zero, bf16_summary=bf16_summary), h) if cut else h
                for j, block in enumerate(blocks[seg][cut:], cut):
                    state, out = block.step(state)
                    t = seg.start + j * 64
                    output[t:t + out.size(0), head] = out
                exits[seg][head] = state
                # C1 replay cannot overwrite the already handed-off tail.
                for j, block in enumerate(prefix):
                    h, out = block.step(h)
                    t = seg.start + j * 64
                    output[t:t + out.size(0), head] = out
    return output, entries, exits
