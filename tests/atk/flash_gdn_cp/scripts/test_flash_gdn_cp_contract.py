"""Host-side checks for contiguous metadata and the independent FP64 reference."""
import importlib.util
from pathlib import Path
import sys
import unittest

import torch

from flash_gdn_cp_cpu import local_summary, token_forward

root = Path(__file__).resolve().parents[4]
module_path = root / "torch_custom/fla_npu/fla_npu/ops/ascendc/_flash_gdn_cp_partition.py"
spec = importlib.util.spec_from_file_location("gdn_cp_partition", module_path)
partition = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = partition
spec.loader.exec_module(partition)


class TestFlashGdnCpContract(unittest.TestCase):
    def test_dense_and_all_aligned(self):
        self.assertEqual(
            partition.build_partition(None, rank=1, world_size=3),
            partition.FlashGdnCpPartition(None, 1, 1, True, 1),
        )
        for rank in range(3):
            self.assertEqual(
                partition.build_partition([0, 40, 64, 128, 192], rank=rank, world_size=3)
                .has_cross_rank_sequences,
                False,
            )

    def test_packed_non_aligned_boundaries(self):
        seq = [0, 32, 189, 317, 381]
        plans = [partition.build_partition(seq, rank=r, world_size=3) for r in range(3)]
        self.assertEqual([p.local_cu_seqlens for p in plans], [(0, 32, 127), (0, 62, 127), (0, 63, 127)])
        self.assertEqual([(p.pre, p.post) for p in plans], [(0, 1), (1, 1), (1, 0)])
        self.assertTrue(all(p.has_cross_rank_sequences for p in plans))
        # The B receive and C send on rank 1 are independent.
        self.assertEqual(list(plans[1].scan_rounds(1, 3)), [(1, 2, 0, False), (2, None, None, False)])

    def test_scan_pairs_and_ordered_coverage(self):
        for size in range(2, 9):
            count = 13
            total = size * count
            for stride in range(1, total + 1):
                boundaries = [*range(0, total, stride), total]
                splits = [partition.build_partition(boundaries, rank=r, world_size=size) for r in range(size)]
                rounds = [list(p.scan_rounds(r, size)) for r, p in enumerate(splits)]
                snapshots = [(r,) for r in range(size)]
                received = [[] for _ in range(size)]
                for step in range(len(rounds[0])):
                    next_snapshots = snapshots.copy()
                    for rank, route in enumerate(rounds):
                        distance, dst, src, merge_tail = route[step]
                        if dst is not None:
                            self.assertEqual(rounds[dst][step][2], rank)
                        if src is not None:
                            self.assertEqual(rounds[src][step][1], rank)
                            received[rank][0:0] = snapshots[src]
                        if merge_tail:
                            self.assertEqual(src, rank - distance)
                            next_snapshots[rank] = snapshots[src] + snapshots[rank]
                    snapshots = next_snapshots
                for rank, predecessors in enumerate(received):
                    self.assertEqual(predecessors, list(range(rank - splits[rank].pre, rank)))

    def test_reject_invalid_packed(self):
        for seq in ([0, 0, 12], [1, 8, 12], [0, 14], [0, 13, 12]):
            with self.assertRaises(ValueError):
                partition.build_partition(seq, rank=1, world_size=3)

    def test_summary_reproduces_nonzero_initial_state_and_split(self):
        rng = torch.Generator().manual_seed(199)
        q = torch.randn(19, 2, 8, generator=rng) * 0.1
        k = torch.randn(19, 2, 8, generator=rng) * 0.1
        v = torch.randn(19, 6, 5, generator=rng) * 0.1
        g = -torch.rand(19, 6, generator=rng) * 0.08
        beta = torch.rand(19, 6, generator=rng) * 2
        initial = torch.randn(6, 8, 5, generator=rng) * 0.1
        expected_o, expected_h = token_forward(q, k, v, g, beta, initial, 0.2)
        out_a, _ = token_forward(q[:7], k[:7], v[:7], g[:7], beta[:7], initial, 0.2)
        ea, ma = local_summary(k[:7], v[:7], g[:7], beta[:7])
        h0 = ma @ initial.double() + ea
        out_b, _ = token_forward(q[7:], k[7:], v[7:], g[7:], beta[7:], h0, 0.2)
        eb, mb = local_summary(k[7:], v[7:], g[7:], beta[7:])
        torch.testing.assert_close(torch.cat((out_a, out_b)), expected_o, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(mb @ h0 + eb, expected_h, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
