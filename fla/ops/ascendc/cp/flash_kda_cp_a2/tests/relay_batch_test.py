"""CPU-only regression tests for the matrix selector and paired msprof parser."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from relay_batch import folder, matrix, profile, read_json, select, write_json
from relay_batch_report import DURATION, FUSED, Invalid, PHASES, START, report


CASE = "A2-N1-P2-H20-L2K-dense"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class BatchFixture(unittest.TestCase):
    suite, case, tokens, total = "main", CASE, 2048, 420
    fused_us = 3

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "report"
        self.pair = root / "reference", root / "fused"
        for directory in self.pair:
            base = directory.name == "reference"
            directory.mkdir()
            plan = dict(variant=directory.name, seed=413, cases=[self.case])
            if self.suite == "16k":
                plan["matrix"] = self.suite
            write_json(directory / "plan.json", plan)
            for rank in range(2):
                d = folder(directory, 20, rank)
                d.mkdir(parents=True)
                (d / "application.ok").touch()
                for phase in PHASES:
                    data = dict(variant=directory.name, case=self.case, edges=[0, 2 * self.tokens],
                                rank=rank, seed=413 + rank,
                                phase=phase, input_sha256="a"*64, sha256="b"*64, finite=True,
                                repeat_exact=True if phase == "measured" else None)
                    if not base:
                        data.update(reference_sha256="b"*64, exact=True, rel_l2=0, max_abs=0)
                    write_json(d / f"{self.case}-{phase}.json", data)
                self.trace(base, rank)

    def trace(self, base, rank, extra=(), omit=()):
        root = folder(self.pair[0 if base else 1], 20, rank)
        path = root / "trace" / "mindstudio_profiler_output" / "op_summary_test.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        ops = (["ChunkKdaFwdPrepare"] + (["PreProcessFwdKernelMerged"] if not rank else []) +
               ["hcom_allGather_", "TensorMove"] + (["MergeFwdBwdKernel_abc"] if rank else []) +
               ["ChunkFwdH", "ChunkKdaFwdFinalize"]) if base else [FUSED]
        shapes = [f"1,20,{self.tokens},128"] * 4 + [f"1,20,{self.tokens}", "20"]
        shapes = shapes + ["2", "128"] if base else ["7"] + shapes + ["", "2"]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Device_id", "OP Type", DURATION, START, "Input Shapes"])
            for i, name in enumerate(["hcom_allReduce_", "Sin", *ops, *extra, "Cos"] * 2):
                if name not in omit:
                    writer.writerow([rank, name, self.fused_us if name == FUSED else 1, i * 10, ";".join(shapes)])

    def run_report(self, status):
        rc = report([self.pair], self.out, self.suite)
        cases = read_csv(self.out / "summary.csv")
        self.assertEqual(len(cases), self.total)
        row, = [r for r in cases if r["status"] != "not_measured"]
        self.assertEqual(row["status"], status)
        self.assertEqual(rc, int(status not in {"candidate", "miss"}))
        return row


class TestBatch(BatchFixture):
    def test_matrix(self):
        self.assertEqual(len(matrix()), 420)
        opts = SimpleNamespace(nodes=2, cp=16, heads="20,32", tokens="2048,8192", layout=None, cases=None)
        self.assertEqual(len(select(opts)), 8)
        opts.nodes = 1
        with self.assertRaises(ValueError):
            select(opts)

    def test_exact_half(self):
        row = self.run_report("candidate")
        self.assertEqual(row["ratio"], "0.5")
        self.assertEqual(len(read_csv(self.out / "per_rank.csv")), 4)
        self.assertEqual(len(read_csv(self.out / "pipe.csv")), 14)

    def test_extra_fused_task(self):
        self.trace(False, 1, extra=["Cast"])
        row = self.run_report("not_eligible")
        self.assertEqual(row["fused_us"], "4")
        self.assertEqual(row["fused_slowest_rank"], "1")

    def test_bad_reference_sequence(self):
        self.trace(True, 1, omit=["hcom_allGather_"])
        self.run_report("invalid")

    def test_missing_marker(self):
        self.trace(False, 0, omit=["Cos"])
        self.run_report("invalid")

    def test_incomplete_run(self):
        (folder(self.pair[0], 20, 1) / "application.ok").unlink()
        self.run_report("missing")

    def test_wrong_input(self):
        for phase in PHASES:
            path = folder(self.pair[1], 20, 1) / f"{CASE}-{phase}.json"
            data = read_json(path)
            path.unlink()
            write_json(path, dict(data, input_sha256="c"*64))
        self.run_report("invalid")

    def test_duplicate_case(self):
        with self.assertRaises(Invalid):
            report([self.pair, self.pair], self.out)


class TestBatch16K(BatchFixture):
    suite, case, tokens, total = "16k", "A2-N1-P2-H20-L16K-dense", 16384, 140

    def test_disjoint_selection(self):
        main, extra = matrix(), matrix("16k")
        self.assertFalse(main.keys() & extra.keys())
        self.assertEqual(len(extra), 140)
        self.assertEqual(sum(c["nodes"] == 1 for c in extra.values()), 60)
        self.assertEqual({c["tokens"] for c in extra.values()}, {16384})
        opts = SimpleNamespace(matrix="16k", nodes=2, cp=16, heads="20,32", tokens="16384",
                               layout="packed", cases=None)
        self.assertEqual(len(select(opts)), 2)
        opts.matrix = "main"
        with self.assertRaises(ValueError):
            select(opts)
        opts.matrix, opts.tokens = "16k", "2048,16384"
        with self.assertRaises(ValueError):
            select(opts)

    def test_16k_candidate(self):
        self.run_report("candidate")
        row, = read_csv(self.out / "coverage.csv")
        self.assertEqual((row["total"], row["measured"], row["candidates"], row["not_measured"]),
                         ("140", "1", "1", "139"))

    def test_16k_regression(self):
        self.fused_us = 7
        self.trace(False, 1)
        self.run_report("miss")
        row, = read_csv(self.out / "coverage.csv")
        self.assertEqual((row["regressions"], row["candidates"]), ("1", "0"))

    def test_main_rejects_16k_pair(self):
        self.assertEqual(report([self.pair], self.out), 1)
        rows = read_csv(self.out / "summary.csv")
        self.assertEqual(len(rows), 420)
        self.assertTrue(all(r["status"] == "not_measured" and r["tokens"] != "16384" for r in rows))

    def test_untagged_16k_plan(self):
        path = self.pair[0] / "plan.json"
        plan = read_json(path)
        del plan["matrix"]
        path.unlink()
        write_json(path, plan)
        self.run_report("invalid")

    def test_profile_plan(self):
        opts = SimpleNamespace(matrix="16k", variant="reference", seed=413, out=self.out)
        with patch("relay_batch.subprocess.run") as launch:
            launch.side_effect = lambda *a, **kw: (folder(self.out, 20, 0) / "application.ok").touch()
            profile(opts, [matrix("16k")[self.case]], 0)
            self.assertEqual(read_json(self.out / "plan.json")["matrix"], "16k")
            opts.variant, opts.refs, opts.matrix = "fused", self.out, "main"
            with self.assertRaises(ValueError):
                profile(opts, [matrix()[CASE]], 0)
            self.assertEqual(launch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
