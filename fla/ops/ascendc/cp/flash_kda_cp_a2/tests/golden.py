"""Independent PyTorch CPU reference for Flash KDA CP.

stage0 takes a single unpadded block in TND order. forward takes *global*
unsplit inputs and produces one rank's native slots in docs/api.md order.
The default path follows the BF16 storage and FP32 accumulation points in
docs/design.md. fp64=True leaves all operations in double for algebra checks.
This models the direct H path, not the distributed transport or kernel timing.
"""
import math
from typing import NamedTuple, Optional

import torch
from torch import Tensor


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _normalize(x, enabled, store):
    # Only rescale rows which could overflow sum of squares. Keep epsilon in
    # the original units even for the all-zero row.
    peak = x.abs().amax(dim=-1, keepdim=True)
    limit = math.sqrt(torch.finfo(x.dtype).max / (2 * x.size(-1)))
    factor = torch.where(peak > limit, peak, 1.)
    unit = x / factor
    inv = torch.rsqrt(unit.square().sum(-1, keepdim=True) + 1.e-6 / factor / factor)
    return (unit * inv if enabled else x).to(store), (inv / factor).squeeze(-1)


def _sigmoid(x):
    # The negative branch also preserves very small representable tails.
    t = (-x.abs()).exp()
    return torch.where(x < 0, t / (1 + t), (1 + t).reciprocal())


def _activate(g, A_log, dt_bias, lower):
    hv = g.size(1)
    if dt_bias is not None:
        _check(dt_bias.shape in ((hv, 128), (hv * 128,)), "invalid dt_bias")
        g = g + dt_bias.to(g.dtype).reshape(hv, 128)
    if A_log is None:
        _check(lower is not None, "unbounded gate requires A_log")
        return lower * _sigmoid(g)
    _check(A_log.shape == (hv,), "invalid A_log")
    a = A_log.to(g.dtype).view(1, hv, 1)
    if lower is not None:
        # A zero argument remains zero even if exp(A_log) overflows.
        if (a.abs() > 80).any():
            t = (a + g.abs().log()).exp()
            z = torch.where(g == 0, 0., t.copysign(g))
        else:
            z = a.exp() * g
        return lower * _sigmoid(z)
    softplus = g.clamp_min(0.) + torch.log1p(torch.exp(-g.abs()))
    if (a.abs() > 80).any() or (g < -80).any():
        log_softplus = torch.where(g < -40., g, softplus.log())
        return -(a + log_softplus).exp()
    return -a.exp() * softplus


def _suffix(g):
    """At j sum gates in (j, end). Avoid exp(-prefix) and inf-inf."""
    return torch.cat((g[1:].flip(0).cumsum(0).flip(0), torch.zeros_like(g[:1])))


def _expand(x, hv):
    return x.repeat_interleave(hv // x.size(1), dim=1)


def _scores(q, k, gate, local, start, end, fast, qk, kk, *, cross_only=False):
    for i in range(start, end):
        stop = start if cross_only else i + 1
        first = 0 if cross_only else start
        if fast:
            diff = local[i] - local[first:stop]
        else:
            diff = _suffix(gate[first:i + 1])[:stop - first]
        keys = diff.exp() * k[first:stop]
        qk[:, i, first:stop] = (q[i] * keys).sum(-1).T
        kk[:, i, first:stop] = (k[i] * keys).sum(-1).T


def _rectangle(q, k, prefix, start, width, store):
    split = start + width
    n, hv, _ = q.shape
    left = max(0, min(width, n - start))
    right = max(0, min(width, n - split))
    minus = torch.zeros((hv, width, 128), dtype=store)
    plus_q, plus_k = torch.zeros_like(minus), torch.zeros_like(minus)
    if left:
        anchor = prefix[start + left - 1]
        col = slice(start, start + left)
        minus[:, :left] = (k[col] * (anchor - prefix[col]).exp()).transpose(0, 1)
        if right:
            row = slice(split, split + right)
            pos = (prefix[row] - anchor).exp()
            plus_q[:, :right] = (q[row] * pos).transpose(0, 1)
            plus_k[:, :right] = (k[row] * pos).transpose(0, 1)
    return dict(start=start, width=width, q_plus=plus_q, k_plus=plus_k, k_minus=minus)


@torch.no_grad()
def stage0(q, k, g, beta, *, A_log=None, dt_bias=None, lower_bound=None,
           use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
           use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
           safe_gate=False, chunk_size=32, fp64=False):
    """Q/K [n,HK,128], g [n,HV,128], beta [n,HV]. Only valid rows.

    Raw scores are [HV,BT,BT] with zero outside S0's domain. Fast rectangles
    contain three [HV,m,128] operands each. The results are unscaled.
    allow_neg_eigval is provided here for the FLA beta activation probe.
    """
    _check(all(x is None or x.device.type == "cpu" for x in (q, k, g, beta, A_log, dt_bias)),
           "CPU tensors required")
    _check(q.ndim == g.ndim == 3 and q.shape == k.shape and q.size(-1) == 128, "invalid Q/K")
    n, hk, _ = q.shape
    hv = g.size(1)
    _check(g.shape == (n, hv, 128) and beta.shape == (n, hv), "invalid g or beta")
    _check(1 <= hk <= hv <= 128 and hv % hk == 0, "invalid head ratio")
    _check(chunk_size in (32, 64) and 0 < n <= chunk_size, "invalid block length")
    _check(lower_bound is None or (use_gate_in_kernel and -5 <= lower_bound < 0), "invalid lower_bound")
    _check(not (safe_gate and use_gate_in_kernel and lower_bound is None), "missing lower_bound")
    _check(not allow_neg_eigval or use_beta_sigmoid_in_kernel, "doubled beta requires sigmoid")
    dtype = torch.float64 if fp64 else torch.float32
    store = torch.float64 if fp64 else torch.bfloat16
    q_hat, q_rstd = _normalize(q.to(dtype), use_qk_l2norm_in_kernel, store)
    k_hat, k_rstd = _normalize(k.to(dtype), use_qk_l2norm_in_kernel, store)
    gate, beta_eff = g.to(dtype), beta.to(dtype)
    if use_gate_in_kernel:
        gate = _activate(gate, A_log, dt_bias, lower_bound)
    if use_beta_sigmoid_in_kernel:
        beta_eff = _sigmoid(beta_eff) * (2 if allow_neg_eigval else 1)
    q = _expand(q_hat.to(dtype), hv)
    k = _expand(k_hat.to(dtype), hv)
    b = chunk_size // 2
    g_local = torch.empty_like(gate)
    half_end = torch.zeros((2, hv, 128), dtype=dtype)
    for lane, part in enumerate(gate.split(b)):
        cum = part.cumsum(0)
        g_local[lane * b:lane * b + len(part)] = cum
        half_end[lane] = cum[-1]
    raw_qk = torch.zeros((hv, chunk_size, chunk_size), dtype=dtype)
    raw_kk = torch.zeros_like(raw_qk)
    leaf = 16 if safe_gate else b
    for i in range(0, n, leaf):
        _scores(q, k, gate, g_local, i, min(n, i + leaf), safe_gate, raw_qk, raw_kk)
    rectangles = []
    if safe_gate:
        # Crossing the half split uses local prefixes for the right operand.
        prefix = g_local.clone()
        prefix[:b] -= half_end[0]
        rectangles.append(_rectangle(q, k, prefix, 0, b, store))
        if chunk_size == 64:
            rectangles.extend(_rectangle(q, k, g_local, i, 16, store) for i in (0, 32))
    return dict(q_hat=q_hat, k_hat=k_hat, q_rstd=q_rstd, k_rstd=k_rstd,
                beta_eff=beta_eff, gate=gate, g_local=g_local, half_end=half_end,
                raw_qk=raw_qk, raw_kk=raw_kk, rectangles=rectangles)


class FlashKdaCpFwdResult(NamedTuple):
    out: Tensor
    final_state: Optional[Tensor]
    H0: Optional[Tensor]
    aqk: Optional[Tensor]
    akk: Optional[Tensor]
    gk: Optional[Tensor]
    w: Optional[Tensor]
    qg: Optional[Tensor]
    kg: Optional[Tensor]
    v_new: Optional[Tensor]
    h: Optional[Tensor]
    q_hat: Optional[Tensor]
    k_hat: Optional[Tensor]
    q_rstd: Optional[Tensor]
    k_rstd: Optional[Tensor]
    beta_eff: Optional[Tensor]


def _complete_scores(s, q, k, bt):
    """S1/S2. Fill only the rectangles skipped by the two S0 lanes."""
    qk, kk = s["raw_qk"].clone(), s["raw_kk"].clone()
    n = len(q)
    for rect in s["rectangles"]:
        i, m = rect["start"], rect["width"]
        rows, cols = slice(i + m, i + 2 * m), slice(i, i + m)
        kt = rect["k_minus"].to(q.dtype).mT
        qk[:, rows, cols] = rect["q_plus"].to(q.dtype) @ kt
        kk[:, rows, cols] = rect["k_plus"].to(q.dtype) @ kt
    if not s["rectangles"] and n > bt // 2:
        _scores(q, k, s["gate"], s["g_local"], bt // 2, n, False, qk, kk, cross_only=True)
    return qk[:, :n, :n], kk[:, :n, :n]


def _inverse(lower, b):
    """S2-S5. Two unit triangular inverses and the ordered cross product."""
    hv, n, _ = lower.shape
    inv = torch.eye(n, dtype=lower.dtype).repeat(hv, 1, 1)
    for start in range(0, n, b):
        for i in range(start, min(n, start + b)):
            for j in range(start, i):
                inv[:, i] -= lower[:, i, j:j + 1] * inv[:, j]
    if n > b:
        inv[:, b:, :b] = -(inv[:, b:, b:] @ (lower[:, b:, :b] @ inv[:, :b, :b]))
    return inv


def _chunk(s, v, state, scale):
    """S1-S11. Work head-first, then export caches as TND for concatenation."""
    n, hv, _ = v.shape
    bt = s["raw_qk"].size(1)
    b = bt // 2
    dtype, store = state.dtype, s["q_hat"].dtype
    q = _expand(s["q_hat"].to(dtype), hv)
    k = _expand(s["k_hat"].to(dtype), hv)
    qk, kk = _complete_scores(s, q, k, bt)
    prefix = s["g_local"].clone()
    prefix[b:] += s["half_end"][0]
    gate = prefix.transpose(0, 1)
    decay = gate.exp()
    beta = s["beta_eff"].T.unsqueeze(-1)
    lower = (beta * kk).tril(-1)
    aqk = (scale * qk).to(store)
    akk = _inverse(lower, b).to(store)
    qg = (scale * q.transpose(0, 1) * decay).to(store)
    kg = (k * _suffix(s["gate"]).exp()).transpose(0, 1).to(store)
    bk = (beta * k.transpose(0, 1) * decay).to(store)
    bv = (beta * v.to(dtype).transpose(0, 1)).to(store)
    w = (akk.to(dtype) @ bk.to(dtype)).to(store)
    u = (akk.to(dtype) @ bv.to(dtype)).to(store)
    snapshot = state.to(store)
    projection = w.to(dtype) @ snapshot.to(dtype)
    history = qg.to(dtype) @ snapshot.to(dtype)
    v_new = (u.to(dtype) - projection).to(store)
    out = (history + aqk.to(dtype) @ v_new.to(dtype)).to(store)
    next_state = decay[:, -1, :, None] * state + kg.to(dtype).mT @ v_new.to(dtype)
    caches = dict(out=out, gk=gate, qg=qg, kg=kg, w=w, v_new=v_new,
                  aqk=torch.nn.functional.pad(aqk, (0, bt - n)),
                  akk=torch.nn.functional.pad(akk, (0, bt - n)))
    return next_state, {key: x.transpose(0, 1) for key, x in caches.items()}


def _nonoverlapping(x):
    # Distinct addresses iff no nonzero bounded index difference has dot
    # product zero with stride. Iterate only the two smaller dimensions,
    # each <= 128. Solve the remaining coordinate arithmetically.
    if min(x.stride()) <= 0:
        return False
    if x.is_contiguous():
        return True
    (u, su), (v, sv), (w, sw) = sorted(zip(x.shape, x.stride()))
    i = torch.arange(1 - u, u)[:, None]
    j = torch.arange(1 - v, v)
    offset = (i * su + j * sv).abs()
    collision = ((i != 0) | (j != 0)) & (offset % sw == 0) & (offset // sw < w)
    return not collision.any()


def _tnd(x, layout, scalar=False):
    batched = layout in ("BSND", "BNSD")
    _check(x.device.type == "cpu" and x.ndim == 3 + batched - scalar, "invalid CPU tensor rank")
    if batched:
        _check(x.shape[0] == 1, "only batch 1 is supported")
        x = x[0]
    return x.transpose(0, 1) if layout in ("BNSD", "NTD") else x


def _boundaries(cu, total):
    if cu is None:
        return [0, total]
    if isinstance(cu, Tensor):
        _check(cu.device.type == "cpu" and cu.ndim == 1 and cu.dtype in (torch.int32, torch.int64),
               "cu_seqlens must be a CPU integer vector")
        cu = cu.tolist()
    cu = list(cu)
    _check(len(cu) >= 2 and all(type(c) is int for c in cu) and cu[0] == 0 and cu[-1] == total
           and all(x < y for x, y in zip(cu, cu[1:])), "invalid sequence boundaries")
    return cu


def _segments(cu, width, last):
    """Yield (piece, start, stop, reset) in global order through the last required piece."""
    for start, stop in zip(cu, cu[1:]):
        a = start
        while a < stop:
            piece = a // width
            if piece > last:
                return
            end = min(stop, (piece + 1) * width)
            yield piece, a, end, a == start
            a = end


@torch.no_grad()
def forward(q, k, v, g, beta, *, world_size, rank, cu_seqlens=None,
            partition_layout="contiguous", layout="BSND", training=False,
            A_log=None, dt_bias=None, initial_state=None, scale=None, lower_bound=None,
            use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
            output_final_state=False, return_intermediate_states=False,
            disable_recompute=False, state_v_first=False, safe_gate=False,
            chunk_size=32, fp64=False):
    """Compute one logical rank from global CPU inputs. Defaults to dense.

    training explicitly selects the native forward save policy. fp64=True
    returns doubles even in low-precision slots. The implementation processes
    predecessors in sequence order and retains only this rank's requested
    caches. No FLA-specific cache conversion is implied by this native API.
    """
    _check(2 <= world_size <= 128 and 0 <= rank < world_size, "invalid native rank or world size")
    _check(partition_layout in ("contiguous", "zigzag"), "invalid partition")
    _check(layout in ("BSND", "BNSD", "TND", "NTD"), "invalid layout")
    _check(initial_state is None and not allow_neg_eigval, "unsupported native option")
    _check(chunk_size == 32 or (chunk_size == 64 and not (
        training or return_intermediate_states or output_final_state)), "BT64 is out-only")
    _check(g.is_contiguous() and beta.is_contiguous(), "g and beta must be contiguous")
    qkv = (q, k, v)
    if layout in ("BSND", "BNSD"):
        _check(all(x.is_contiguous() for x in qkv), "batched inputs must be contiguous")
    q, k, v, g = (_tnd(x, layout) for x in (q, k, v, g))
    beta = _tnd(beta, layout, scalar=True)
    total, hk, dim = q.shape
    hv = v.shape[1]
    _check(dim == 128 and q.shape == k.shape and v.shape == g.shape == (total, hv, 128)
           and beta.shape == (total, hv), "incompatible input shapes")
    _check(1 <= hk <= hv <= 128 and hv % hk == 0, "invalid head ratio")
    if layout in ("TND", "NTD"):
        _check(all(_nonoverlapping(x) for x in qkv), "overlapping or zero-stride input")
    if not fp64:
        _check(all(x.dtype == torch.bfloat16 for x in (q, k, v)), "BF16 Q/K/V required")
        _check(all(x.dtype in (torch.bfloat16, torch.float32) for x in (beta, g)), "invalid g/beta dtype")
        _check(all(x is None or x.dtype == torch.float32 for x in (A_log, dt_bias)), "FP32 gate parameters required")
    scale = 1 / math.sqrt(dim) if scale is None else scale
    _check(math.isfinite(scale), "scale must be finite")
    cu = _boundaries(cu_seqlens, total)
    pieces = (rank,) if partition_layout == "contiguous" else (rank, 2 * world_size - 1 - rank)
    count = world_size * len(pieces)
    _check(total >= count and total % count == 0, "invalid partition length")
    width = total // count
    full = training and disable_recompute
    requested = ["out"]
    if training:
        requested.extend(("aqk", "akk"))
        if use_qk_l2norm_in_kernel:
            requested.extend(("q_hat", "k_hat", "q_rstd", "k_rstd"))
        if use_beta_sigmoid_in_kernel:
            requested.append("beta_eff")
    if full:
        requested.extend(("gk", "w", "qg", "kg", "v_new"))
    tokens = {key: [] for key in requested}
    states = dict(H0=[], h=[], final_state=[])
    dtype = torch.float64 if fp64 else torch.float32
    store = torch.float64 if fp64 else torch.bfloat16
    for piece, a, end, reset in _segments(cu, width, pieces[-1]):
        if reset:
            state = torch.zeros((hv, dim, 128), dtype=dtype)
        local = piece in pieces
        if local and training and a == piece * width:
            states["H0"].append(state)
        for start in range(a, end, chunk_size):
            ix = slice(start, min(end, start + chunk_size))
            if local and (full or return_intermediate_states):
                states["h"].append(state.to(store))
            s = stage0(q[ix], k[ix], g[ix], beta[ix], A_log=A_log, dt_bias=dt_bias,
                       lower_bound=lower_bound, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                       use_gate_in_kernel=use_gate_in_kernel,
                       use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                       safe_gate=safe_gate, chunk_size=chunk_size, fp64=fp64)
            state, chunk = _chunk(s, v[ix], state, scale)
            if local:
                for name in requested:
                    tokens[name].append(chunk[name] if name in chunk else s[name])
        if local and output_final_state:
            states["final_state"].append(state)

    result = dict.fromkeys(FlashKdaCpFwdResult._fields)
    for name, values in tokens.items():
        data = torch.cat(values)
        if name == "out":
            result[name] = data.unsqueeze(0) if layout in ("BSND", "BNSD") else data
        else:
            result[name] = data.transpose(0, 1).unsqueeze(0).contiguous()
    for name, values in states.items():
        if values:
            data = torch.stack(values)
            result[name] = data.mT.contiguous() if state_v_first else data
    return FlashKdaCpFwdResult(**result)
