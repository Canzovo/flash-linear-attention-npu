# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import json
import sys
from types import SimpleNamespace

import pytest

from scan_cache_check import BANK_CASES, CASES, RECEIVER_CASES, audit, cases, parse_args, run


def test_native_adapter_keeps_case_selection():
    assert not parse_args([]).native
    args = parse_args(["--native", "--all-gates", "--reverse", "--cut", "0"])
    assert args.native and args.all_gates and args.reverse and args.cut == 0
    assert args.matrix == CASES


def test_terminal_order_requires_zero_cut():
    assert parse_args(["--local-first", "--cut", "0"]).local_first
    for args in ([], ["--cut", "1"], ["--bank-boundaries"]):
        with pytest.raises(SystemExit):
            parse_args(["--local-first", *args])


def test_bank_boundaries():
    matrix = list(cases(4, BANK_CASES))
    assert len(matrix) == 14
    for layout in ("dense", "packed"):
        lengths = [c["tokens"] for c in matrix if c["layout"] == layout]
        assert [((n - 8192 - 1) // 2048, n // 7232) for n in lengths] == [
            (1, 1), (2, 1), (2, 1), (3, 1), (3, 1), (3, 2), (3, 2)]
        assert all(c["heads"] == 64 for c in matrix)


def test_receiver_boundaries():
    shapes = list(cases(4, RECEIVER_CASES))
    for layout in ("dense", "packed"):
        sizes = [(c["heads"], c["tokens"]) for c in shapes if c["layout"] == layout]
        assert sizes == [(64, 12287), (64, 16383), (64, 16384), (96, 16384)]
        assert [(n - 10240) // 2048 for _, n in sizes] == [0, 2, 3, 3]
    assert parse_args([]).matrix == CASES
    assert parse_args(["--cut", "0"]).matrix == CASES
    assert parse_args(["--bank-boundaries"]).matrix == BANK_CASES
    assert parse_args(["--receiver-boundaries", "--reverse", "--all-gates"]).matrix == RECEIVER_CASES


@pytest.mark.parametrize("options", [
    ["--bank-boundaries", "--cut", "0"],
    ["--receiver-boundaries", "--cut", "3"],
    ["--bank-boundaries", "--receiver-boundaries"],
])
def test_exclusive_cache_suites(options):
    with pytest.raises(SystemExit) as error:
        parse_args(options)
    assert error.value.code == 2


@pytest.mark.parametrize("options", [
    ["--compare", "control", "candidate"],
    ["--world", "4", "--compare", "control", "./control"],
])
def test_compare_requires_world_and_distinct_inputs(options, capsys):
    with pytest.raises(SystemExit) as error:
        parse_args(options)
    assert error.value.code == 2
    assert "supply a world and distinct measurements" in capsys.readouterr().err


def test_cache_matrix():
    matrix = list(cases(4))
    assert {c["heads"] for c in matrix} == {32, 64, 96}
    for layout in ("dense", "packed"):
        lengths = {c["tokens"] for c in matrix if c["layout"] == layout}
        assert {63, 64, 65, 127, 128, 129, 511, 512, 1024, 8064, 8191, 8192, 8193, 8320} <= lengths
        assert {10239, 10240, 10241, 12289, 14337, 16383, 16384} <= lengths
    for case in matrix:
        edges = case["cu_seqlens"]
        assert edges[0] == 0 and edges[-1] == 4 * case["tokens"]
        assert list(edges) == sorted(set(edges))
    with pytest.raises(ValueError):
        list(cases(1))


@pytest.mark.parametrize("defect", (None, "rank", "count", "digest", "incomplete", "reorder", "boundary"))
def test_cache_audit(tmp_path, defect):
    shapes = list(cases(2))
    for pe in range(2):
        rows = [dict(pe=pe, rank=1-pe, world=2, heads=c["heads"], tokens=c["tokens"],
                     gate=gate, layout=c["layout"], inputs="e"*64, output="0"*64)
                for c in shapes for gate in ("G0", "G6")]
        if pe == 1:
            if defect == "boundary":
                rows[-1]["cu_seqlens"] = [0, 2 * rows[-1]["tokens"]]
            if defect == "rank":
                rows[-1]["rank"] = pe
            if defect == "count":
                rows.pop()
            if defect == "digest":
                rows[-1]["inputs"] = "xx"*32
            if defect == "reorder":
                rows.reverse()
        with (tmp_path / f"cache-{pe}.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        message = "" if defect == "incomplete" else f"validated {pe}\n"
        (tmp_path / f"rank{pe}").write_text(message)
    if defect is None:
        assert len(audit(tmp_path, 2, True)) == 4 * len(shapes)
    else:
        with pytest.raises(ValueError):
            audit(tmp_path, 2, True)


@pytest.mark.parametrize("cut", range(5))
def test_fixed_cut_is_part_of_trace(tmp_path, cut):
    test_cache_audit(tmp_path, None)
    with pytest.raises(ValueError):
        audit(tmp_path, 2, True, cut=cut)
    for pe in range(2):
        path = tmp_path / f"cache-{pe}.jsonl"
        rows = [dict(json.loads(line), scan=3, cut=cut, send_first=True)
                for line in path.read_text().splitlines()]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert len(audit(tmp_path, 2, True, cut=cut)) == 4 * len(list(cases(2)))
    with pytest.raises(ValueError):
        audit(tmp_path, 2, True)
    with pytest.raises(ValueError):
        audit(tmp_path, 2, True, cut=(cut + 1) % 5)
    rows[-1]["send_first"] = False
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        audit(tmp_path, 2, True, cut=cut)


@pytest.mark.parametrize("defect", ("output", "input", "scan", "nan", "runtime"))
def test_worker_does_not_leave_peers_on_value_mismatch(tmp_path, monkeypatch, defect):
    calls = []
    closed = []
    shapes = list(cases(4))[:2]

    class Tensor(str):
        device = 0

    class Session:
        def __init__(self, *args, **kwargs):
            self.cache = {}

        def prepare(self, case, device):
            assert device == 0
            self.prepared = case["layout"]

        def __call__(self, inputs, case, rank):
            assert self.prepared == case["layout"]
            self.prepared = None
            self.last_scan = 1
            self.cache[case["layout"]] = True
            calls.append(case["layout"])
            if len(calls) == 3:
                if defect == "runtime":
                    raise RuntimeError("transport failed")
                if defect == "input":
                    inputs[0] = "changed"
                if defect == "scan":
                    self.last_scan = 2
                if defect in ("output", "nan"):
                    return defect
            return "ok"

        def close(self):
            closed.append(len(calls))

    def isfinite(result):
        return SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: result != "nan"))

    torch = SimpleNamespace(npu=SimpleNamespace(set_device=lambda i: None), isfinite=isfinite)
    matrix = SimpleNamespace(g0_npu_inputs=lambda *args: [Tensor("x")] * 4)
    paired = SimpleNamespace(Bridge=Session, digest=lambda values: "".join(values))
    for name, module in (("torch", torch), ("matrix", matrix), ("paired", paired)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("scan_cache_check.cases", lambda world, matrix: shapes)
    monkeypatch.chdir(tmp_path)
    for key, val in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "4")):
        monkeypatch.setenv(key, val)
    if defect == "runtime":
        with pytest.raises(RuntimeError, match="transport failed"):
            run(True, ("G0",))
        assert closed == [3]
        return
    with pytest.raises(ValueError, match="1 failed cache checks on PE 0"):
        run(True, ("G0",))
    assert closed == [4] and calls == ["dense", "packed", "packed", "dense"]
    assert not (tmp_path / "cache-0.jsonl").exists()
    failure = json.loads((tmp_path / "cache-failures-0.jsonl").read_text())
    assert failure["visit"] == 1 and failure["observed"]["rank"] == 3
    assert failure["first"]["output"] == "ok"
    assert failure["finite"] == (defect != "nan")
    assert (failure["actual_scan"] != failure["expected_scan"]) == (defect == "scan")
    assert (failure["inputs_after"] != failure["first"]["inputs"]) == (defect == "input")


@pytest.mark.parametrize("opts", [
    ["--pair-heads"], ["--direct-table", "x", "--cut", "3"],
    ["--direct-table", "x", "--pair-heads", "--cut", "0"],
    ["--direct-table", "x", "--local-first", "--cut", "0"],
])
def test_direct_policy_rejects_incompatible_flags(opts):
    with pytest.raises(SystemExit):
        parse_args(opts)


def test_direct_policy_needs_single_host():
    opts = ["--direct-table", "x", "--cut", "0"]
    for topology in ([], ["--hosts-by-pe", "0", "1"]):
        with pytest.raises(SystemExit):
            parse_args(opts + topology)
    assert parse_args(opts + ["--hosts-by-pe", "1", "1"]).hosts_by_pe == [1, 1]


def test_stream_requires_direct_table():
    flags = ["--stream-table", "stream.csv", "--cut", "0", "--hosts-by-pe", "0", "0"]
    with pytest.raises(SystemExit):
        parse_args(flags)
    args = parse_args(flags + ["--direct-table", "direct.csv"])
    assert args.stream_table.name == "stream.csv"


def test_column_table_requires_stream_model():
    flags = ["--column-table", "columns.csv", "--cut", "0", "--hosts-by-pe", "0", "0",
             "--direct-table", "direct.csv"]
    with pytest.raises(SystemExit):
        parse_args(flags)
    args = parse_args(flags + ["--stream-table", "stream.csv"])
    assert args.column_table.name == "columns.csv"
