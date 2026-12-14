"""CPU-only checks for KDA sequence partitions, independent of the Ascend runtime."""

import importlib.util
from itertools import accumulate, chain, repeat
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import torch


# Loading only the host metadata module avoids importing the installed NPU package.
SOURCE = Path(__file__).resolve().parents[6] / "torch_custom/fla_npu/fla_npu/kda_cp_context.py"
SPEC = importlib.util.spec_from_file_location("kda_cp_context", SOURCE)
cp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cp)

LAYOUTS = ("contiguous", "zigzag")


def token_reference(edges, world, layout):
    """Label every token by sequence, then split the labels into equal pieces."""
    labels = list(chain.from_iterable(repeat(i, b - a) for i, (a, b) in enumerate(zip(edges, edges[1:]))))
    width = len(labels) // (world * (2 if layout == "zigzag" else 1))
    pieces = [Counter(labels[i:i + width]) for i in range(0, len(labels), width)]
    # Ordered counts represent nonempty local segments. Count dependencies
    # by visiting the other pieces containing each boundary sequence.
    parts = []
    for i, counts in enumerate(pieces):
        first, last = next(iter(counts)), next(reversed(counts))
        pre = sum(first in c for c in pieces[:i])
        post = sum(last in c for c in pieces[i + 1:])
        conv = sum(c[first] for c in pieces[:i])
        parts.append((list(counts.values()), pre, post, conv))
    for rank in range(world):
        selected = [parts[rank]] if layout == "contiguous" else [parts[rank], parts[-rank - 1]]
        sizes, pre, post, conv = zip(*selected)
        cu = [0, *accumulate(chain.from_iterable(sizes))]
        if layout == "contiguous":
            expected = dict(pre_num_ranks=pre[0], post_num_ranks=post[0],
                            is_first_rank=pre[0] == 0, is_last_rank=post[0] == 0,
                            pre_num_conv_tokens=conv[0])
        else:
            expected = dict(part_len=width, front_num_seqs=len(sizes[0]),
                            pre_num_ranks_by_part=pre, post_num_ranks_by_part=post,
                            is_first_by_part=tuple(n == 0 for n in pre),
                            is_last_by_part=tuple(n == 0 for n in post),
                            pre_num_conv_tokens_by_part=conv)
        yield cu, expected


class TestCPContext(unittest.TestCase):
    def check_partitions(self, edges, world, layout):
        global_cu = torch.tensor(edges, dtype=torch.int64)
        for rank, (cu, fields) in enumerate(token_reference(edges, world, layout)):
            with self.subTest(cp=world, rank=rank, layout=layout, total=edges[-1], sequences=len(edges) - 1):
                ctx = cp.get_cp_cu_seqlens(global_cu, world_size=world, rank=rank, layout=layout)
                self.assertIsInstance(ctx, cp.FLACPContext)
                self.assertEqual(ctx.layout, layout)
                self.assertEqual(ctx.num_seqs, len(cu) - 1)
                self.assertFalse(ctx.is_cp_enabled)
                for actual in (ctx.cu_seqlens, ctx.cu_seqlens_cpu):
                    self.assertEqual(actual.device.type, "cpu")
                    self.assertEqual(actual.dtype, torch.int32)
                    self.assertEqual(actual.tolist(), cu)
                for name, expected in fields.items():
                    self.assertEqual(getattr(ctx, name), expected, name)
                if layout == "zigzag":
                    self.assertEqual(cu[ctx.front_num_seqs], ctx.part_len)
        self.assertEqual(global_cu.tolist(), edges)

    def test_all_sizes_dense_and_packed(self):
        # Packed lengths follow the 1:2:10:3 model case, including odd group sizes.
        for world in range(1, 129):
            unit = world * 4
            for layout in LAYOUTS:
                self.check_partitions([0, 16 * unit], world, layout)
                self.check_partitions([0, unit, 3 * unit, 13 * unit, 16 * unit], world, layout)

    def test_exact_and_offset_cuts(self):
        for world in (1, 2, 3, 5, 8, 17, 31, 64, 127, 128):
            for layout in LAYOUTS:
                count = world * (2 if layout == "zigzag" else 1)
                # One token per piece, including a sequence through the zigzag turn.
                self.check_partitions([0, count], world, layout)
                self.check_partitions(list(range(count + 1)), world, layout)
                total = count * 17
                for shifts in ((0,), (-1,), (1,), (-1, 1), (-1, 0, 1)):
                    edges = {0, 1, total - 1, total}
                    edges.update(cut + delta for cut in range(17, total, 17) for delta in shifts)
                    self.check_partitions(sorted(edges), world, layout)

    def test_long_counts_and_global_int64(self):
        ctx = cp.get_cp_cu_seqlens(torch.tensor([0, 128 * 16384]), world_size=128, rank=0, layout="zigzag")
        self.assertEqual(ctx.cu_seqlens.tolist(), [0, 8192, 16384])
        self.assertEqual(ctx.pre_num_ranks_by_part, (0, 255))
        self.assertEqual(ctx.post_num_ranks_by_part, (255, 0))
        self.assertEqual(ctx.pre_num_conv_tokens_by_part, (0, 255 * 8192))
        limit = 2**31 - 1
        global_cu = torch.tensor([0, limit - 1, limit + 1, 2 * limit], dtype=torch.int64)
        ctx = cp.get_cp_cu_seqlens(global_cu, world_size=2, rank=1)
        self.assertEqual(ctx.cu_seqlens.tolist(), [0, 1, limit])
        self.assertEqual(ctx.pre_num_conv_tokens, 1)

    def test_group_cpu_mirror_and_copy(self):
        group = object()
        edges = [0, 7, 19, 39, 48]
        source = torch.tensor(edges, dtype=torch.int64)
        mirror = torch.tensor(edges, dtype=torch.int32)
        for layout in LAYOUTS:
            expected, fields = list(token_reference(edges, 3, layout))[1]
            with (patch.object(cp.dist, "get_world_size", return_value=3),
                  patch.object(cp.dist, "get_rank", return_value=1),
                  patch.object(source, "tolist", side_effect=AssertionError("unexpected device readback"))):
                ctx = cp.build_cp_context(source, group, cu_seqlens_cpu=mirror, layout=layout,
                                          use_tf32x3_affine_chain=True, conv1d_kernel_size=4)
            self.assertTrue(ctx.is_cp_enabled)
            self.assertIs(ctx.group, group)
            self.assertEqual(ctx.conv1d_kernel_size, 4)
            saved = ctx.copy_for_backward()
            self.assertIsNot(saved, ctx)
            self.assertIs(saved.group, group)
            self.assertEqual(saved.layout, layout)
            self.assertEqual(saved.conv1d_kernel_size, 4)
            for name, value in fields.items():
                self.assertEqual(getattr(saved, name), value)
            for field in ("cu_seqlens", "cu_seqlens_cpu"):
                self.assertNotEqual(getattr(ctx, field).data_ptr(), getattr(saved, field).data_ptr())
            ctx.cu_seqlens.zero_()
            ctx.cu_seqlens_cpu.zero_()
            self.assertEqual(saved.cu_seqlens.tolist(), expected)
            self.assertEqual(saved.cu_seqlens_cpu.tolist(), expected)
            self.assertEqual(mirror.tolist(), edges)
            self.assertEqual(source.tolist(), edges)
        empty = cp.FLACPContext().copy_for_backward()
        self.assertEqual(empty.num_seqs, 0)
        self.assertFalse(empty.is_cp_enabled)

    def test_invalid_boundaries(self):
        for edges in ([], [0], [1, 8], [0, 0], [0, -1, 4], [0, 2, 2, 8],
                      [0, 4, 3, 8], [0, 1], [0, 7], [0, 2**32]):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                cp.get_cp_cu_seqlens(torch.tensor(edges, dtype=torch.int64), world_size=2, rank=0)
        for bad in (torch.tensor([[0, 8]]), torch.tensor([0., 8.]), torch.tensor([0, 8], dtype=torch.int16)):
            with self.assertRaises(ValueError):
                cp.get_cp_cu_seqlens(bad, world_size=2, rank=0)
        with self.assertRaises(ValueError):
            cp.get_cp_cu_seqlens(torch.tensor([0, 6]), world_size=2, rank=1, layout="zigzag")

    def test_invalid_group_and_options(self):
        cu = torch.tensor([0, 516], dtype=torch.int32)
        for options in ({}, {"world_size": 2}, {"world_size": 0, "rank": 0},
                        {"world_size": 129, "rank": 0}, {"world_size": 2, "rank": -1},
                        {"world_size": 2, "rank": 2}, {"world_size": 2, "rank": 1, "layout": "cyclic"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                cp.get_cp_cu_seqlens(cu, **options)
        for fn, kwargs in ((cp.FLACPContext, {}), (cp.build_cp_context, dict(cu_seqlens=cu, group=object())),
                           (cp.get_cp_cu_seqlens, dict(cu_seqlens=cu, world_size=2, rank=0))):
            with self.assertRaises(ValueError):
                fn(**kwargs, use_tf32x3_affine_chain=False)
            with self.assertRaises(TypeError):
                fn(**kwargs, unsupported_option=True)


if __name__ == "__main__":
    unittest.main()
