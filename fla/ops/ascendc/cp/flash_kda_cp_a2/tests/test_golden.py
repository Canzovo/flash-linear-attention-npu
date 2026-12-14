"""CPU self-checks. Run python -B -m unittest -v test_golden from this directory.

These are algebra, rounding and layout invariants, not ATK tolerances or
validation against native hardware. Generated inputs use a fixed local seed.
"""
import math
import unittest

import torch

import golden


def inputs(total, hk=1, hv=2):
    rng = torch.Generator().manual_seed(1701)

    def normal(*dims):
        return torch.randn(*dims, generator=rng)

    return (normal(total, hk, 128).bfloat16(), normal(total, hk, 128).bfloat16(),
            normal(total, hv, 128).bfloat16(), normal(total, hv, 128),
            normal(total, hv).bfloat16())


def activated(data, lower=None):
    """Independent FP64 preparation of the fixture with all switches enabled."""
    q, k, v, g, beta = (x.double() for x in data)
    ratio = v.size(1) // k.size(1)

    def norm(x):
        return (x / (x.square().sum(-1, keepdim=True) + 1.e-6).sqrt()).repeat_interleave(ratio, 1)

    z = g + BIAS.double().reshape(2, 128)
    a = A_LOG.double().exp()[:, None]
    gate = -a * torch.logaddexp(z, torch.zeros_like(z)) if lower is None else lower / (1 + (-a * z).exp())
    return norm(q), norm(k), v, gate, beta.sigmoid()


def recurrent(data, bounds, scale, lower=None):
    """Token reference with no CP splitting, chunk inverse or rounded snapshots."""
    q, k, v, g, beta = activated(data, lower)
    h = torch.zeros(v.size(1), 128, 128, dtype=torch.float64)
    before, after, out = [], [], []
    for i in range(len(q)):
        if i in bounds:
            h = torch.zeros_like(h)
        before.append(h)
        h = g[i].exp().unsqueeze(-1) * h
        residual = beta[i, :, None] * (v[i] - torch.einsum("hk,hkv->hv", k[i], h))
        h = h + torch.einsum("hk,hv->hkv", k[i], residual)
        after.append(h)
        out.append(scale * torch.einsum("hk,hkv->hv", q[i], h))
    return torch.stack(out), torch.stack(before), torch.stack(after)


A_LOG = torch.tensor([-1.2, -2.5])
BIAS = torch.linspace(-1, 1, 256)
ACT = dict(use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
           use_beta_sigmoid_in_kernel=True, A_log=A_LOG, dt_bias=BIAS)
FULL = dict(training=True, disable_recompute=True, output_final_state=True)
CP = dict(world_size=2, rank=1, layout="TND")


class StageZero(unittest.TestCase):
    def test_tail_mask_prefix_and_rectangles(self):
        for bt in (32, 64):
            for n in (1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64):
                if n > bt:
                    continue
                for fast in (False, True):
                    with self.subTest(bt=bt, n=n, fast=fast):
                        x, y, _, g, beta = data = inputs(n)
                        s = golden.stage0(x, y, g, beta, chunk_size=bt, safe_gate=fast,
                                          lower_bound=-5., fp64=True, **ACT)
                        q, k, _, gate, eff = activated(data, -5.)
                        torch.testing.assert_close(s["gate"], gate)
                        torch.testing.assert_close(s["beta_eff"], eff)
                        ends = torch.zeros_like(s["half_end"])
                        for lane, part in enumerate(gate.split(bt // 2)):
                            a = lane * (bt // 2)
                            ends[lane] = part.sum(0)
                            torch.testing.assert_close(s["g_local"][a:a + len(part)], part.cumsum(0))
                        torch.testing.assert_close(s["half_end"], ends)
                        leaf = 16 if fast else bt // 2
                        full = gate.cumsum(0)
                        for raw, query in (("raw_qk", q), ("raw_kk", k)):
                            expected = torch.zeros_like(s[raw])
                            for i in range(n):
                                j = i // leaf * leaf
                                keys = k[j:i + 1] * (full[i] - full[j:i + 1]).exp()
                                expected[:, i, j:i + 1] = (query[i] * keys).sum(-1).T
                            torch.testing.assert_close(s[raw], expected)
                        rects = s["rectangles"]
                        self.assertEqual(len(rects), (3 if bt == 64 else 1) if fast else 0)
                        for rect in rects:
                            a, m = rect["start"], rect["width"]
                            split = a + m
                            for name, source in (("q_plus", q), ("k_plus", k), ("k_minus", k)):
                                anchor = min(split, n) - 1
                                indices = slice(a, split) if name == "k_minus" else slice(split, split + m)
                                diff = full[indices] - full[anchor]
                                vals = source[indices] * (-diff if name == "k_minus" else diff).exp()
                                torch.testing.assert_close(rect[name][:, :len(vals)], vals.transpose(0, 1))
                                self.assertFalse(rect[name][:, len(vals):].count_nonzero())

    def test_extremes_and_stable_difference(self):
        q = torch.zeros(3, 1, 128, dtype=torch.bfloat16)
        q[1:, :, 0] = torch.finfo(torch.bfloat16).max
        g = torch.zeros_like(q, dtype=torch.float32)
        g[0] = -1.e30
        g[2] = -0.5
        beta = torch.tensor([[-100.], [0.], [100.]])
        s = golden.stage0(q, q, g, beta, use_qk_l2norm_in_kernel=True,
                          use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True)
        self.assertTrue(s["q_hat"].isfinite().all())
        self.assertEqual(s["q_hat"][1, 0, 0], 1)
        self.assertAlmostEqual(s["q_rstd"][0, 0].item(), 1000., places=3)
        self.assertAlmostEqual(s["raw_kk"][0, 2, 1].item(), math.exp(-0.5), places=6)
        self.assertEqual(s["beta_eff"][-1], 2)
        g[0], g[1], g[2] = -1000., 0., 1000.
        args = dict(A_log=torch.tensor([1000.]), use_gate_in_kernel=True)
        bounded = golden.stage0(q, q, g, beta, use_qk_l2norm_in_kernel=True, lower_bound=-5., **args)
        self.assertEqual(bounded["gate"][:, 0, 0].tolist(), [0., -2.5, -5.])
        unbounded = golden.stage0(q[:1], q[:1], g[:1], beta[:1], **args)
        self.assertEqual(unbounded["gate"][0, 0, 0], -1.)
        unit = golden.stage0(q[:1], q[:1], g[1:2], beta[:1], use_gate_in_kernel=True, lower_bound=-1.)
        self.assertEqual(unit["gate"][0, 0, 0], -0.5)

    def test_passthrough_and_rounding(self):
        q, k, _, g, beta = inputs(33)
        g = -g.abs().bfloat16()
        s = golden.stage0(q, k, g, beta, chunk_size=64)
        for field, expected in (("q_hat", q), ("k_hat", k), ("gate", g.float()), ("beta_eff", beta.float())):
            self.assertTrue(torch.equal(s[field], expected))
        s = golden.stage0(q, k, g, beta, chunk_size=64, lower_bound=-5., safe_gate=True, **ACT)
        self.assertEqual(s["raw_qk"].dtype, torch.float32)
        self.assertEqual(s["q_hat"].dtype, torch.bfloat16)
        self.assertEqual(s["rectangles"][0]["q_plus"].dtype, torch.bfloat16)
        self.assertEqual(s["rectangles"][0]["q_plus"].shape, (2, 32, 128))
        self.assertEqual(s["rectangles"][0]["q_plus"][:, 1:].count_nonzero(), 0)
        expected = q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1.e-6)
        self.assertTrue(torch.equal(s["q_hat"], expected.bfloat16()))


class NativeForward(unittest.TestCase):
    def test_token_reference_and_order(self):
        # Three non-power-of-two ranks. Width 35 in zigzag, including the
        # same-rank fold and a full chunk followed by a tail in a piece.
        data = inputs(210)
        scale = -0.375
        for lower, bounds, layout in ((None, [0, 210], "contiguous"),
                                      (-5., [0, 1, 35, 66, 149, 170, 210], "zigzag")):
            out, before, after = recurrent(data, bounds, scale, lower)
            for rank in range(3):
                got = golden.forward(*data, world_size=3, rank=rank, layout="TND", training=True,
                                     cu_seqlens=bounds, partition_layout=layout, scale=scale,
                                     safe_gate=lower is not None, lower_bound=lower, fp64=True,
                                     return_intermediate_states=True, output_final_state=True, **ACT)
                if layout == "contiguous":
                    pieces = [(70 * rank, 70 * (rank + 1))]
                else:
                    pieces = [(35 * rank, 35 * (rank + 1)), (35 * (5 - rank), 35 * (6 - rank))]
                ids, first, last, chunks = [], [], [], []
                for lo, hi in pieces:
                    ids.extend(range(lo, hi))
                    first.append(lo)
                    cuts = [lo] + [c for c in bounds if lo < c < hi] + [hi]
                    for a, b in zip(cuts, cuts[1:]):
                        chunks.extend(range(a, b, 32))
                        last.append(b - 1)
                for name, expected in (("out", out[ids]), ("H0", before[first]),
                                       ("h", before[chunks]), ("final_state", after[last])):
                    torch.testing.assert_close(getattr(got, name), expected, atol=1.e-12, rtol=1.e-12)

    def test_bt64_inference(self):
        data = inputs(134)
        for lower in (None, -1.):
            out, _, _ = recurrent(data, [0, 134], 1 / math.sqrt(128), lower)
            got = golden.forward(*data, chunk_size=64, safe_gate=lower is not None,
                                 lower_bound=lower, fp64=True, **ACT, **CP)
            torch.testing.assert_close(got.out, out[67:], atol=1.e-12, rtol=1.e-12)
            self.assertTrue(all(x is None for x in got[1:]))

    def test_slots_layout_retention_and_state_axes(self):
        data = inputs(132)
        opts = dict(partition_layout="zigzag", cu_seqlens=torch.tensor([0, 38, 40, 132]),
                    world_size=2, rank=1, safe_gate=True, lower_bound=-5., **ACT)
        result = golden.forward(*data, layout="TND", **opts, **FULL)
        self.assertEqual(result._fields, ("out", "final_state", "H0", "aqk", "akk", "gk", "w", "qg",
                                          "kg", "v_new", "h", "q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff"))
        state = (2, 128, 128)
        factor = (1, 2, 66, 32)
        token = (1, 2, 66, 128)
        shapes = [(66, 2, 128), (4, *state), (2, *state), factor, factor, *([token] * 5),
                  (5, *state), (1, 1, 66, 128), (1, 1, 66, 128), (1, 1, 66), (1, 1, 66), (1, 2, 66)]
        for idx, (x, expected) in enumerate(zip(result, shapes, strict=True)):
            self.assertEqual(x.shape, expected)
            self.assertEqual(x.dtype, torch.float32 if idx in (1, 2, 5, 13, 14, 15) else torch.bfloat16)
            self.assertTrue(x.is_contiguous() and x.isfinite().all())
        self.assertTrue(torch.equal(result.h[0], result.H0[0].bfloat16()))
        self.assertTrue(torch.equal(result.final_state[2], result.H0[1]))
        self.assertTrue(torch.equal(result.h[3], result.H0[1].bfloat16()))
        self.assertEqual(result.h[1:3].count_nonzero(), 0)
        # Check each selected cache against a repeat with different axis order.
        for layout in ("TND", "NTD", "BNSD", "BSND"):
            converted = []
            for j, x in enumerate(data):
                if layout in ("NTD", "BNSD"):
                    x = x.transpose(0, 1).contiguous()
                if layout.startswith("B"):
                    x = x[None]
                elif j < 3:
                    storage = torch.empty((*x.shape[:-1], 257), dtype=x.dtype)
                    storage[..., 1::2] = x
                    x = storage[..., 1::2]
                    self.assertEqual(x.storage_offset(), 1)
                converted.append(x)
            actual = golden.forward(*converted, layout=layout, state_v_first=True, **opts, **FULL)
            for i, (x, y) in enumerate(zip(result, actual)):
                if i in (1, 2, 10):
                    x = x.mT
                if i == 0 and layout.startswith("B"):
                    x = x[None]
                self.assertTrue(torch.equal(x, y), (layout, result._fields[i]))
        for train, want_h, expected in ((False, False, {0}), (False, True, {0, 10}),
                                         (True, False, {0, 2, 3, 4, 11, 12, 13, 14, 15})):
            got = golden.forward(*data, layout="TND", training=train, return_intermediate_states=want_h, **opts)
            self.assertEqual({i for i, x in enumerate(got) if x is not None}, expected)
            for i in expected:
                self.assertTrue(torch.equal(got[i], result[i]))

    def test_manual_bf16_slots_and_zero_scale(self):
        # One-hot Q/K makes all BF16 cast points exact for this two-token block.
        q = torch.zeros((4, 1, 128), dtype=torch.bfloat16)
        q[:, :, 0] = 1
        v = torch.zeros_like(q)
        v[:, 0, 7] = torch.tensor([2., 4., 6., 8.])
        g = torch.zeros_like(q)
        beta = torch.full((4, 1), 0.5)
        for scale in (0., 0.5):
            got = golden.forward(q, q, v, g, beta, scale=scale, **CP, **FULL)
            self.assertTrue(all(x is None for x in got[11:]))
            self.assertEqual(got.H0[0, 0, 0, 7], 2.5)
            self.assertEqual(got.final_state[0, 0, 0, 7], 6.125)
            self.assertEqual(got.akk[0, 0, :, :2].tolist(), [[1., 0.], [-0.5, 1.]])
            self.assertEqual(got.aqk[0, 0, :, :2].tolist(), [[scale, 0.], [scale, scale]])
            self.assertEqual(got.gk.count_nonzero(), 0)
            self.assertEqual(got.w[0, 0, :, 0].tolist(), [0.5, 0.25])
            self.assertEqual(got.qg[0, 0, :, 0].tolist(), [scale, scale])
            self.assertEqual(got.kg[0, 0, :, 0].tolist(), [1., 1.])
            self.assertEqual(got.v_new[0, 0, :, 7].tolist(), [1.75, 1.875])
            self.assertEqual(got.out[:, 0, 7].tolist(), [scale * 4.25, scale * 6.125])

    def test_cp128_full_dependency(self):
        # D=1. With orthonormal K and beta=1, the active state row is the
        # latest V, an exact integer marker through all 256 logical pieces.
        q = torch.zeros(256, 1, 128, dtype=torch.bfloat16)
        q[:, 0, 11] = 1
        v = torch.zeros_like(q)
        v[:, 0, 17] = torch.arange(1, 257)
        result = golden.forward(q, q, v, torch.zeros_like(q), torch.ones(256, 1),
                                layout="TND", world_size=128, rank=0, partition_layout="zigzag",
                                scale=1., **FULL)
        self.assertEqual(result.H0[:, 0, 11, 17].tolist(), [0., 255.])
        self.assertEqual(result.final_state[:, 0, 11, 17].tolist(), [1., 256.])
        self.assertEqual(result.out[:, 0, 17].tolist(), [1., 256.])

    def test_invalid_cases(self):
        data = inputs(8)
        for kw in (dict(initial_state=torch.zeros(1)), dict(allow_neg_eigval=True),
                   dict(chunk_size=64, training=True), dict(chunk_size=16), dict(scale=float("inf")),
                   dict(cu_seqlens=[0, 1, 1, 8]), dict(cu_seqlens=[0, 7]),
                   dict(use_gate_in_kernel=True), dict(lower_bound=0.), dict(lower_bound=-1.),
                   dict(use_gate_in_kernel=True, safe_gate=True, A_log=A_LOG),
                   dict(partition_layout="stripe")):
            with self.subTest(options=kw), self.assertRaises(ValueError):
                golden.forward(*data, **CP, **kw)
        with self.assertRaises(ValueError):
            golden.forward(*inputs(9), **CP)
        with self.assertRaises(ValueError):
            golden.forward(*inputs(8, 2, 3), **CP)
        with self.assertRaises(ValueError):
            overlapping = data[0].as_strided((8, 1, 128), (1, 128, 1))
            golden.forward(overlapping, *data[1:], **CP)


if __name__ == "__main__":
    unittest.main()
