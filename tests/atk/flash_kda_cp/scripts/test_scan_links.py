# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import unittest

from _kda_cp_plan import build_plan
from scan_links import LEVELS, scan_links


class DoublingTest(unittest.TestCase):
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

    def test_zigzag_requires_a_separate_schedule(self):
        with self.assertRaises(ValueError):
            scan_links(build_plan((0, 400), (0, 1), layout="zigzag"), 0)


if __name__ == "__main__":
    unittest.main()
