# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import json

import pytest

from scan_cache_check import audit, cases


def test_cache_matrix():
    matrix = list(cases(4))
    assert {c["heads"] for c in matrix} == {32, 64, 96}
    for layout in ("dense", "packed"):
        lengths = {c["tokens"] for c in matrix if c["layout"] == layout}
        assert {63, 64, 65, 127, 128, 129, 511, 512, 1024, 8064, 8191, 8192, 8193, 8320, 16384} <= lengths
    for case in matrix:
        edges = case["cu_seqlens"]
        assert edges[0] == 0 and edges[-1] == 4 * case["tokens"]
        assert list(edges) == sorted(set(edges))
    with pytest.raises(ValueError):
        list(cases(1))


@pytest.mark.parametrize("defect", (None, "rank", "count", "digest", "incomplete", "reorder"))
def test_cache_audit(tmp_path, defect):
    shapes = list(cases(2))
    for pe in range(2):
        rows = [dict(pe=pe, rank=1-pe, world=2, heads=c["heads"], tokens=c["tokens"],
                     gate=gate, layout=c["layout"], inputs="e"*64, output="0"*64)
                for c in shapes for gate in ("G0", "G6")]
        if pe == 1:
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
