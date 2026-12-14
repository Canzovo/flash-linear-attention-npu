# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Test the raw Safe Gate inputs independently of NPU execution."""
import math

import pytest
import torch

from scan_cache_check import ALL_GATES, DEFAULT_GATES, set_gate


@pytest.mark.parametrize("gate", ALL_GATES)
def test_gate_channels(gate):
    raw = torch.arange(2 * 3 * 128, dtype=torch.bfloat16).reshape(1, 2, 3, 128)
    before = raw.clone()
    set_gate(raw, gate)
    if gate == "G0":
        assert torch.equal(raw, before)
    elif gate == "G8":
        assert (raw[..., ::2] == -100).all() and (raw[..., 1::2] == 100).all()
    else:
        target = dict(G3=0.9, G4=0.99, G5=0.999, G6=0.9999, G7=0.9999)[gate]
        p = -math.log(target) / 5
        value = torch.tensor(math.log(p) - math.log1p(-p), dtype=raw.dtype)
        assert (raw[..., ::2] == value).all()
        if gate == "G7":
            assert torch.equal(raw[..., 1::2], before[..., 1::2])
        else:
            assert (raw[..., 1::2] == value).all()


def test_gate_sweep_preserves_fast_check():
    assert DEFAULT_GATES == ("G0", "G6")
    assert ALL_GATES == ("G0", "G3", "G4", "G5", "G6", "G7", "G8")
