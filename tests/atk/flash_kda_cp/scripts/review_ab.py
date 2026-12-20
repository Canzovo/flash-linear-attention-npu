"""Interleave reference and candidate dispatches in one A3 session."""
import ctypes as ct
import os
import json
import sys
from pathlib import Path

import torch
import torch_npu
import torch.distributed as dist
from host_g0 import Operator
from matrix import g0_npu_inputs, cases
from paired import digest, check

import hashlib
def order(idx,it):
    q=list(map(int,sys.argv[2].split(',')))
    if not it:return q
    offset=(idx+(it-1)//2)%len(q)
    q=q[offset:]+q[:offset]
    return q if it%2 else q[::-1]
print("library",hashlib.sha256(Path(os.environ["FLASH_KDA_CP_LIB"]).read_bytes()).hexdigest())
rank = int(os.environ['RANK'])
cp = int(os.environ['WORLD_SIZE'])
torch.npu.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group(backend='gloo')
dist.barrier()
torch.npu.synchronize()
op = Operator(rank, cp, None, [i // 16 for i in range(cp)])
op.lib.FlashKdaCpTestSelect.argtypes = [ct.c_int]
op.lib.FlashKdaCpTestSelect.restype = None
matrix = list(cases('main')) + list(cases('extended'))
repeat = int(sys.argv[1])
for idx in map(int, sys.argv[3:]):
    c = matrix[idx]
    assert c['cp'] == cp
    print('case', idx, flush=True)
    inputs = g0_npu_inputs(c, rank)
    fp = digest(inputs)
    reference = None
    for turn in range(repeat+1):
        for choose in order(idx,turn):
            if not repeat: print("start",idx,choose,flush=True)
            op.lib.FlashKdaCpTestSelect(choose)
            op.prepare(c, inputs[0].device)
            main = op.allocation['groups'] - op.allocation['helpers']
            assert main == (16 if c['heads']==32 else 24) and op.launch_scan==1
            torch.npu.synchronize()
            dist.barrier()
            result = op(inputs, c, rank)
            torch.npu.synchronize()
            check(op.lib.FlashKdaCpCheck())
            output = result.cpu().contiguous()
            assert output.dtype == torch.bfloat16 and tuple(output.shape) == (1,c["tokens"],c["heads"],128)
            same = reference is not None and torch.equal(original.view(torch.int16),output.view(torch.int16))
            sig = reference if same else digest([output])
            if reference is None:
                assert bool(torch.isfinite(output).all())
                reference = sig
                original = output
            if reference!=sig:
                print("difference",idx,(original.float()-output.float()).abs().max().item(),flush=True)
                if not Path(f"diff-{rank}-{idx}-{choose}.pt").exists():
                    torch.save((original,output),f"diff-{rank}-{idx}-{choose}.pt")
            row = dict(rank=rank,cp=cp,idx=idx,v=choose,it=turn,main=main,allocation=op.allocation,route=op.launch_scan,
                       local=int(op.last_local),inputs=fp,outputs=sig,match=sig==reference)
            with Path(f'ab-{rank}.jsonl').open("a") as handle:
                print(json.dumps(row), file=handle)
            if sig!=reference: assert bool(torch.isfinite(output).all()), (rank, idx, turn, choose)
            del output,result
    assert fp == digest(inputs)
    print('pass',idx,flush=True)
    del inputs,original
dist.barrier()
op.close()
dist.destroy_process_group()
print('validated',rank,flush=True)
