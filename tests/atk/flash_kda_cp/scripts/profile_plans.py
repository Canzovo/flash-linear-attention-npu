# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Profile Bridge.view on a real device with msprof Host API timestamps."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path


HITS = 256
ROUNDS = 5
LAYERS = (8, 32, 64, 128)


def protocol(indices):
    for index in indices:
        for scan in (1, 2):
            yield index, scan, "build", 0, 1
    for iteration in range(ROUNDS):
        order = indices if iteration % 2 == 0 else reversed(indices)
        for index in order:
            for scan in ((2, 1) if iteration % 2 == 0 else (1, 2)):
                for phase in (("hit", "empty") if iteration % 2 == 0 else ("empty", "hit")):
                    yield index, scan, phase, iteration, HITS


def layer_protocol(indices):
    for iteration in range(ROUNDS):
        order = indices if iteration % 2 == 0 else reversed(indices)
        for index in order:
            for scan in ((2, 1) if iteration % 2 == 0 else (1, 2)):
                for depth in LAYERS[iteration % 4:] + LAYERS[:iteration % 4]:
                    yield index, scan, "layers", iteration, depth


def run(layers=False):
    import torch
    from matrix import cases, g0_npu_inputs
    from paired import Bridge, check, digest

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if world != 16:
        raise ValueError("expected all 16 devices of one host")
    selected = {i: c for i, c in enumerate(cases("extended")) if c["cp"] == world}
    if len(selected) != 18:
        raise ValueError("incomplete calibration suite")
    bridge = Bridge(rank, world, 1, hosts_by_pe=(0,) * world, route_mask=3)
    acl = ct.CDLL("libascendcl.so")
    devices = ct.c_uint32()
    addr = ct.byref(devices)
    marker = acl.aclrtGetDeviceCount
    marker.argtypes = [ct.POINTER(ct.c_uint32)]
    sync = acl.aclrtSynchronizeDeviceWithTimeout
    sync.argtypes = [ct.c_int32]
    data, resident = [], {}
    try:
        inputs = g0_npu_inputs(selected[0], rank)
        device = inputs[0].device
        # Make the NPU and the allocator ready, leaving the plan cache empty.
        torch.tensor([0, 1, 2], device=device, dtype=torch.int32)
        torch.npu.synchronize()
        check(marker(addr))
        if devices.value < world:
            raise ValueError("not enough visible devices")
        steps = layer_protocol if layers else protocol
        for index, scan, phase, iteration, repeats in steps(tuple(selected)):
            case = selected[index]
            bridge.scan = scan
            if layers:
                # Evict before the window. Each group pays exactly one build
                # followed by (depth - 1) lookups on a single stream.
                bridge.cache.clear()
            before = len(bridge.cache)
            check(sync(60000))
            # Three markers before the call and two after. The two outer
            # synchronization calls drain unrelated work and are not timed.
            check(marker(addr))
            check(marker(addr))
            check(marker(addr))
            if phase == "build":
                result = bridge.view(case, device)
                torch.npu.synchronize()
            elif phase == "layers":
                for _ in range(repeats):
                    result = bridge.view(case, device)
                torch.npu.synchronize()
            elif phase == "hit":
                for _ in range(repeats):
                    result = bridge.view(case, device)
            else:
                for _ in range(repeats):
                    pass
            check(marker(addr))
            check(marker(addr))
            check(sync(60000))
            if phase == "build":
                resident[index, scan] = result
            elif phase == "hit" and result is not resident[index, scan]:
                raise ValueError("device metadata was replaced")
            if (len(bridge.cache) != before + int(phase in ("build", "layers")) or
                    phase != "empty" and bridge.last_scan != scan):
                raise ValueError("incorrect cache transition")
            data.append([index, scan, phase, iteration, repeats])
        if layers:
            # Populate both strategies again for the forward check below.
            for index, case in selected.items():
                for scan in (1, 2):
                    bridge.scan = scan
                    resident[index, scan] = bridge.view(case, device)
        if len(resident) != len(bridge.cache) or len(resident) != 36:
            raise ValueError("incorrect final plan count")
        # Both plans must remain usable after repeated transitions.
        fingerprints = {}
        for scan in (2, 1, 2, 1):
            bridge.scan = scan
            bridge.prepare(selected[0], inputs[0].device)
            y = bridge(inputs, selected[0], rank)
            if not torch.isfinite(y).all().item():
                raise ValueError("nonfinite result")
            fingerprint = digest((y,))
            if fingerprints.setdefault(scan, fingerprint) != fingerprint:
                raise ValueError("unstable output after revisiting a plan")
        if len(bridge.cache) != 36:
            raise ValueError("forward rebuilt an existing plan")
        result = dict(rank=rank, world=world, plans=len(bridge.cache), samples=data,
                      tree=fingerprints[2], doubling=fingerprints[1])
    finally:
        bridge.close()
    Path(f"plans-{rank}.json").write_text(json.dumps(result))
    print("validated", rank, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", action="store_true")
    run(parser.parse_args().layers)
