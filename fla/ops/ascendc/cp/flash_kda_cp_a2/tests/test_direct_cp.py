"""CPU-only checks for direct CP plans and timing gates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from decimal import Decimal

from direct_cp import plan
from direct_report import host_windows, summary


class TestDirect(unittest.TestCase):
    def test_plans(self):
        for n in (2, 4, 8):
            main = plan(n, "main")
            self.assertEqual(len(main), 60)
            self.assertEqual(len(plan(n, "16k")), 20)
            self.assertEqual({r["tokens"] for r in main}, {2048, 4096, 8192})
            self.assertEqual({r["hv"] for r in main}, {20,28,32,40,56,60,64,80,84,96})
            self.assertTrue(all(r["lag_rank"] == -1 and r["lag_us"] == 0 for r in main))
            test = plan(n, "stagger")
            self.assertEqual(len(test), 12)
            self.assertEqual({r["lag_rank"] for r in test}, {0, n//2, n-1})
            self.assertEqual({r["lag_us"] for r in test}, {1000, 8000, 25000})

    def test_strict_threshold(self):
        samples = [{"e2e_speedup": Decimal(s), "base_e2e_us": Decimal(s), "fused_e2e_us": Decimal(1)}
                   for s in ("1.999999", "2.0", "2.000001")]
        result = summary(samples, "all", "e2e")
        self.assertEqual((result["gt2"], result["ge2"]), (1, 2))

    def test_prediction(self):
        wait = "aclrtSynchronizeDeviceWithTimeout"
        query, launch = "aclnnFlashKdaCpA2GetWorkspaceSize","aclnnFlashKdaCpA2"
        sin, cos = "aclnnInplaceSin","aclnnInplaceCos"
        schema = [sin,cos,wait,query,sin,launch,query,cos,sin,wait,launch,query,wait,cos]
        with TemporaryDirectory() as temp:
            f=Path(temp)/"host.json"
            def audit(seq):
                events=[dict(ph="X",pid=1,tid=1 if x in (sin,cos) else 2,ts=i*10,dur=2,
                             name="AscendCL@"+x) for i,x in enumerate(seq)]
                f.write_text(json.dumps(events))
                return host_windows(f,[{"hv":20,"case":"prediction"}],True,True,True)
            a,=audit(schema)
            self.assertEqual((a["e2e_us"],a["to_launch_us"],a["to_query_us"]),(30,8,18))
            for seq in (schema[:3]+schema[4:],schema[:3]+[query]+schema[3:],schema[:11]+schema[12:],schema[:10]+[query,launch]+schema[12:],
                        schema[:12]+[query]+schema[12:],schema[3:],schema[:-1],
                        schema[:7]+["hcom_allGather_"]+schema[7:]):
                with self.assertRaises(ValueError):
                    audit(seq)

    def test_window(self):
        def example(tag, i, thread):
            return dict(ph="X", pid=1, tid=thread, ts=str(10*i), dur=2, name="AscendCL@"+tag)

        sync = "aclrtSynchronizeDeviceWithTimeout"
        query = "aclnnFlashKdaCpA2GetWorkspaceSize"
        fused = "aclnnFlashKdaCpA2"
        sin, cos = "aclnnInplaceSin", "aclnnInplaceCos"
        events = [example(tag, i, 10 if tag in (query, sync) else 12) for i, tag in
                  enumerate([sin, query, fused, cos, sin, sync, query, fused, sync, cos])]
        with TemporaryDirectory() as temp:
            path = Path(temp)/"events.json"

            def parse(data):
                path.write_text(json.dumps(data), encoding="utf-8")
                return host_windows(path, [{"case":"synthetic-test"}], True)

            self.assertEqual(parse(events)[0]["e2e_us"], Decimal(30))
            direct = [dict(e, tid=10) if e["name"].endswith(fused) else e for e in events]
            with self.assertRaises(ValueError):
                parse(direct)
            self.assertEqual(host_windows(path, [{"case":"test"}], True, True)[0]["e2e_us"], Decimal(30))
            for pos, key in ((6, "tid"), (7, "tid"), (9, "tid"), (7, "pid")):
                wrong = list(direct)
                wrong[pos] = dict(direct[pos], **{key: 15})
                path.write_text(json.dumps(wrong), encoding="utf-8")
                with self.assertRaises(ValueError):
                    host_windows(path, [{"case":"test"}], True, True)
            # The next warmup may be queried before the dispatch thread
            # processes Cos, but only AFTER this case's terminal sync.
            more = events + [dict(x, ts=str(100+int(x["ts"]))) for x in events]
            more[11]["ts"] = "85"
            path.write_text(json.dumps(more), encoding="utf-8")
            jobs = [{"case":"first"}, {"case":"second"}]
            self.assertEqual(len(host_windows(path, jobs, True)), 2)
            more[11]["ts"] = "81"
            path.write_text(json.dumps(more), encoding="utf-8")
            with self.assertRaises(ValueError):
                host_windows(path, jobs, True)
            for extra in ("aclrtValueWait", "aclrtValueWrite", "hcom_allReduce_", "hcom_allGather_", sync):
                with self.assertRaises(ValueError):
                    parse(events + [example(extra, 6, 10)])
            with self.assertRaises(ValueError):
                parse(events[:-1])
            with self.assertRaises(ValueError):
                parse(events[:-2] + [dict(events[-2], tid=20), events[-1]])


if __name__ == "__main__":
    unittest.main()
