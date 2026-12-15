# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import unittest

from _kda_cp_plan import build_plan
from scan_links import LEVELS, cut_order, scan_links


class DoublingTest(unittest.TestCase):
    def test_outgoing_first_reorders_complete_peer_tables(self):
        for world in (2, 4, 8, 16, 32, 64, 128):
            n = world * 2048
            for mapping in (tuple(range(world)), tuple(reversed(range(world)))):
                for edges in ((0, n), (0, n // 16, 3 * n // 16, 13 * n // 16, n),
                              (0, 65, 512, 1024, n - 1, n)):
                    plan = build_plan(edges, mapping)
                    for rank, part in enumerate(plan.partitions):
                        original = scan_links(plan, rank)
                        order = cut_order(plan, rank, True, require_incoming=True)
                        changed = scan_links(plan, rank, order=order)
                        incoming = part.segments[0] != plan.chains[part.segments[0].seq][0]
                        self.assertEqual(order, cut_order(plan, rank, incoming))
                        width = 2 * LEVELS
                        self.assertEqual(len(changed), width * len(part.segments))
                        for pos, i in enumerate(order):
                            self.assertEqual(changed[pos * width:(pos + 1) * width],
                                             original[i * width:(i + 1) * width])
                        if order[0]:
                            outgoing = part.segments[order[0]]
                            self.assertEqual(outgoing, plan.chains[outgoing.seq][0])
                            self.assertGreater(len(plan.chains[outgoing.seq]), 1)

    def test_outgoing_only_and_intersection(self):
        plan = build_plan((0, 512, 1536, 6656, 8192), reversed(range(8)))
        self.assertEqual(cut_order(plan, 0, True), [1, 0])
        self.assertEqual(cut_order(plan, 0, True, require_incoming=True), [0, 1])
        for rank in (1, 6):
            self.assertEqual(cut_order(plan, rank, True, require_incoming=True), [1, 0])

    def test_exclusive_order(self):
        for world in range(2, 129):
            n = 100 * world
            for edges in ((0, n), (0, n//16, 3*n//16, 13*n//16, n), (0, 1, 100, n-1, n)):
                for mapping in (tuple(range(world)), tuple(reversed(range(world)))):
                    plan = build_plan(edges, mapping)
                    table = {}
                    for rank, part in enumerate(plan.partitions):
                        peers = scan_links(plan, rank)
                        self.assertEqual(len(peers), 2 * LEVELS * len(part.segments))
                        for i, seg in enumerate(part.segments):
                            table[seg] = peers[2*LEVELS*i:2*LEVELS*(i+1)]
                    for chain in plan.chains:
                        pes = [mapping[x.rank] for x in chain]
                        full = {pe: (pe,) for pe in pes}
                        for d in range(LEVELS):
                            prev = full.copy()
                            for i, seg in enumerate(chain):
                                me = pes[i]
                                left, right = table[seg][d], table[seg][LEVELS+d]
                                if left >= 0:
                                    self.assertEqual(prev[left][-1], pes[i-(1<<d)])
                                    self.assertEqual(table[chain[i-(1<<d)]][LEVELS+d], me)
                                    full[me] = prev[left] + prev[me]
                                if right >= 0:
                                    self.assertLess(i+(1<<d), len(chain)-1)
                                    self.assertEqual(right, pes[i+(1<<d)])
                                    self.assertEqual(table[chain[i+(1<<d)]][d], me)
                            self.assertEqual(full[pes[-1]], (pes[-1],))
                        for i in range(1, len(pes)):
                            self.assertEqual(full[pes[i-1]], tuple(pes[:i]))

    def test_completed_prefix_never_needs_a(self):
        # For distance s, sender i has a complete prefix when i < s.
        # Its receiver i+s must finish exactly at this level. Keep the
        # off-by-one cases and nontrivial PE order in the same proof.
        for world in range(2, 129):
            order = tuple(range(0, world, 2)) + tuple(range(1, world, 2))
            total = 128 * world
            plan = build_plan((0, 43, total // 3, 2 * total // 3, total - 19, total), order)
            for chain in plan.chains:
                peers = []
                for seg in chain[:-1]:
                    parts = plan.partitions[seg.rank].segments
                    pos = parts.index(seg) * 2 * LEVELS
                    peers.append(scan_links(plan, seg.rank)[pos:pos + 2 * LEVELS])
                final = set()
                for d in range(LEVELS):
                    s = 1 << d
                    # All sends precede the receiver's update at this level.
                    previous = final.copy()
                    for i, row in enumerate(peers):
                        if row[LEVELS + d] < 0:
                            continue
                        j = i + s
                        receiver = peers[j]
                        self.assertEqual(row[LEVELS + d], order[chain[j].rank])
                        self.assertEqual(receiver[d], order[chain[i].rank])
                        state_only = row[d] < 0
                        self.assertEqual(state_only, d + 1 == LEVELS or receiver[d + 1] < 0)
                        self.assertEqual(state_only, i == 0 or i in previous)
                        self.assertNotIn(j, final)
                        if state_only:
                            final.add(j)
                self.assertEqual(final, set(range(1, len(peers))))

    def test_zigzag_requires_a_separate_schedule(self):
        with self.assertRaises(ValueError):
            scan_links(build_plan((0, 400), (0, 1), layout="zigzag"), 0)


class CutOrderTest(unittest.TestCase):
    def test_only_move_an_independent_sender(self):
        for world in (2, 3, 4, 8, 16, 32, 64, 128):
            total = 256 * world
            for edges in ((0, total), (0, 1, 2, 43, 256, total),
                          (0, 63, 256 + 17, 256 + 98, 256 + 101, total),
                          (0, total // 16, 3 * total // 16, 13 * total // 16, total)):
                plan = build_plan(edges, tuple(reversed(range(world))))
                for rank, part in enumerate(plan.partitions):
                    logical = list(range(len(part.segments)))
                    outgoing = [i for i, seg in enumerate(part.segments)
                                if seg.slot < plan.chains[seg.seq][-1].slot]
                    self.assertLessEqual(len(outgoing), 1)
                    self.assertEqual(cut_order(plan, rank), logical)
                    order = cut_order(plan, rank, True)
                    self.assertEqual(order, outgoing + [i for i in logical if i not in outgoing])
                    if order != logical:
                        seg = part.segments[order[0]]
                        self.assertEqual(plan.chains[seg.seq][0], seg)
                        self.assertNotEqual(seg.seq, part.segments[0].seq)

    def test_zigzag_preserves_fold(self):
        plan = build_plan((0, 400), (0, 1), layout="zigzag")
        self.assertEqual(cut_order(plan, 0), list(range(len(plan.partitions[0].segments))))
        with self.assertRaises(ValueError):
            cut_order(plan, 0, True)


if __name__ == "__main__":
    unittest.main()
