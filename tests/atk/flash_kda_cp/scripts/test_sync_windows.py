# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
from decimal import Decimal

import pytest

from sync_windows import match_sync


def inputs():
    events = [dict(ts=str(t * 10), dur="1.2", pid=1, tid=3) for t in range(13)]
    events[4]["dur"] = "4.6"
    calls = [dict(index=4, iteration=0, variant="base", rank=0, start_us="31.2", end_us="44.6", us="13.4"),
             dict(index=4, iteration=0, variant="fused", rank=0, start_us="71.2", end_us="81.2", us="10")]
    return events, calls


def test_match_by_sync_return():
    events, calls = inputs()
    base, fused = match_sync(events[::-1], calls[::-1])
    assert base["duration_us"] == Decimal("13.4")
    assert base["before_sync_us"] == fused["before_sync_us"] == Decimal("8.8")
    assert base["sync_us"] == Decimal("4.6")
    assert fused["sync_us"] == Decimal("1.2")
    assert fused["variant"] == "fused"


@pytest.mark.parametrize("change", [dict(dur="-1"), dict(dur="NaN"), dict(tid=1),
                                    dict(ts="39"), dict(ts="30"), dict(pid=0)])
def test_reject_bad_sync(change):
    events, calls = inputs()
    events[4].update(change)
    with pytest.raises(ValueError):
        match_sync(events, calls)


def test_incomplete_or_duplicate():
    events, calls = inputs()
    with pytest.raises(ValueError):
        match_sync(events[1:], calls)
    calls[1]["variant"] = "base"
    with pytest.raises(ValueError):
        match_sync(events, calls)
