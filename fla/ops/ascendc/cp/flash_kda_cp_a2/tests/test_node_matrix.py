"""Run the same case selector as the launcher, before torch or msprof."""
import unittest
from unittest.mock import patch
import steady
import node_main


class SingleHostMatrix(unittest.TestCase):
    def test_matrix(self):
        totals = dict(main=0, **{"16k": 0})
        for n in (2,4,8):
            for suite,c in node_main.cases(n):
                self.assertIn(c["hv"], node_main.HEADS)
                totals[suite]+=1
        self.assertEqual(totals, {"main":180,"16k":60})

    def test_reject_replaced_archived_row(self):
        old = steady.bt.matrix
        def mutate(suite):
            rows=old(suite)
            first=next(k for k,c in rows.items() if c["nodes"]==1 and c["cp"]==2)
            return {**rows, first:dict(rows[first], hv=0)}
        with patch.object(steady.bt, "matrix", side_effect=mutate), self.assertRaises(ValueError):
            steady.cases(2)


if __name__ == "__main__":
    unittest.main()
