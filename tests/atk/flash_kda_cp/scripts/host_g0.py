# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Run the paired G0 measurement through the standalone C++ Host API."""
import ctypes as ct
import os

import torch

import paired

I = ct.c_int32
P = ct.POINTER(I)


class Top(ct.Structure):
    _fields_ = [("world", I), ("rank", I), ("pe", P), ("host", P)]


class Shape(ct.Structure):
    _fields_ = [("heads", I), ("tokens", I), ("n", I), ("seq", ct.POINTER(ct.c_int64))]


class Info(ct.Structure):
    _fields_ = [("route", I), ("local", I), ("groups", I), ("helpers", I),
                ("local_bytes", ct.c_uint64), ("symmetric_bytes", ct.c_uint64)]


class Operator:
    workspace = True

    def __init__(self, rank, world, scan, hosts_by_pe, *args, **kwargs):
        lib = self.lib = ct.CDLL(os.environ["FLASH_KDA_CP_LIB"])
        lib.FlashKdaCpOpen.argtypes = [ct.POINTER(Top), ct.c_char_p, ct.c_void_p]
        lib.FlashKdaCpPrepare.argtypes = [ct.POINTER(Shape), ct.POINTER(Info)]
        lib.FlashKdaCpForward.argtypes = [ct.c_void_p] * 7
        lib.FlashKdaCpClose.argtypes = []
        if not hosts_by_pe or len(hosts_by_pe) != world:
            raise ValueError("expected one host id per PE")
        topo = Top(world, rank, (I * world)(*range(world)), (I * world)(*hosts_by_pe))
        stream = torch.npu.current_stream().npu_stream
        paired.check(lib.FlashKdaCpOpen(ct.byref(topo), os.environ["BOOTSTRAP"].encode(), stream))

    def prepare(self, case, device):
        edges = case["cu_seqlens"]
        shape = Shape(case["heads"], case["tokens"], len(edges), (ct.c_int64 * len(edges))(*edges))
        info = Info()
        paired.check(self.lib.FlashKdaCpPrepare(ct.byref(shape), ct.byref(info)))
        self.launch_scan = info.route
        self.last_scan = 1 if info.route == 1 else 3
        self.last_cut = None if info.route == 1 else 0
        self.last_send_first = info.route != 1
        self.last_local = bool(info.local)
        self.last_pair = info.route == 4
        self.last_stream = info.route == 5
        self.last_columns = info.route == 6
        self.allocation = dict(local_bytes=info.local_bytes, symmetric_bytes=info.symmetric_bytes,
                               helpers=info.helpers, groups=info.groups)

    def __call__(self, inputs, case, rank):
        q = inputs[0]
        out = torch.empty((1, case["tokens"], case["heads"], 128), dtype=q.dtype, device=q.device)
        paired.check(self.lib.FlashKdaCpForward(*(t.data_ptr() for t in inputs), out.data_ptr()))
        return out

    def close(self):
        paired.check(self.lib.FlashKdaCpClose())


def helper_cases(suite):
    """Exercise the 20+4 fit, including a partial five-worker team."""
    reference = list(paired.cases(suite))
    for heads in (40, 56, 80):
        for case in reference[:2]:
            yield dict(case, heads=heads)


if __name__ == "__main__":
    factory = helper_cases if os.environ.get("KDA_TEST_MIX20") == "1" else paired.cases
    paired.main(Operator, factory)