"""Default CPU scheduling. One msprof child per rank, one SHMEM session per head count.

Use the relay_batch tests on PYTHONPATH. Main and 16K have separate plans.
E.g. torchrun --standalone --nproc-per-node=2 steady.py reference --out base
     torchrun --standalone --nproc-per-node=2 steady.py fused --out trial --refs base
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import shlex
import subprocess
import sys
import relay_batch as bt

HEADS = (20, 28, 32, 40, 56, 60, 64, 80, 84, 96)


def cases(n):
    if n not in (2, 4, 8):
        raise ValueError("this benchmark is single-host CP2/4/8 only")
    out=[]
    for suite in bt.MATRICES:
        rows=[(suite,c) for c in bt.matrix(suite).values() if c["nodes"]==1 and c["cp"]==n]
        lengths = (2048,4096,8192) if suite=="main" else (16384,)
        expected = {(h,t,l) for h in HEADS for t in lengths for l in ("dense","packed")}
        dims = [(r["hv"],r["tokens"],r["layout"]) for _,r in rows]
        if len(dims)!=len(expected) or set(dims)!=expected:
            raise ValueError(f"unexpected single-host {suite} matrix for CP{n}")
        out.extend(rows)
    return sorted(out,key=lambda x:(x[1]["hv"],x[1]["tokens"],x[1]["layout"]))

def plan(args,rows,rank):
    for suite in bt.MATRICES:
        names=[c["case"] for s,c in rows if s==suite]
        p=dict(variant=args.variant,matrix=suite,seed=args.seed,cases=names)
        if args.refs:
            expected=bt.read_json(args.refs/suite/"plan.json")
            assert expected==dict(p,variant="reference")
        if rank==0:
            (args.out/suite).mkdir(parents=True,exist_ok=True)
            bt.write_json(args.out/suite/"plan.json",p)
    d=args.out/f"rank{rank}"
    d.mkdir(exist_ok=False,parents=True)
    cmd=shlex.join([sys.executable,*sys.argv,"--worker"])
    subprocess.run(["msprof",f"--output={d/'trace'}",f"--application={cmd}"],check=True)
    if not (d/"complete.ok").is_file():raise RuntimeError("missing worker completion")

def worker(args,rows,rank):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    bt.single.torch,bt.single.dist=torch,dist
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl",timeout=timedelta(seconds=240))
    try:
        if args.refs:
            from fla_npu.cp import create_flash_kda_cp_session
        with torch.no_grad():
            marker=torch.ones(64,device="npu",dtype=torch.float32)
            for h in sorted({c["hv"] for _,c in rows}):
                phase_dirs=[]
                for s in bt.MATRICES:
                    d=bt.folder(args.out/s,h,rank)
                    d.mkdir(parents=True,exist_ok=False)
                    phase_dirs.append(d)
                cm=create_flash_kda_cp_session(cp_group=None,num_heads=h) if args.refs else nullcontext()
                with cm as session:
                    for s,c in rows:
                        if c["hv"]!=h:continue
                        opt=argparse.Namespace(**vars(args))
                        opt.out=args.out/s
                        opt.refs=args.refs/s if args.refs else None
                        bt.run_case(torch,dist,opt,c,rank,session,marker)
                dist.barrier()
                torch.npu.synchronize()
                for d in phase_dirs:(d/"application.ok").touch(exist_ok=False)
    finally:
        dist.destroy_process_group()
    (args.out/f"rank{rank}"/"complete.ok").touch(exist_ok=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("variant",choices=("reference","fused"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--refs",type=Path)
    p.add_argument("--seed",type=int,default=413)
    p.add_argument("--timeout",type=int,default=60)
    p.add_argument("--worker",action="store_true")
    args=p.parse_args()
    n,rank=int(os.environ["WORLD_SIZE"]),int(os.environ["RANK"])
    if n not in (2,4,8) or int(os.environ["LOCAL_WORLD_SIZE"])!=n:
        raise ValueError("this benchmark is single-host CP2/4/8 only")
    assert (args.variant=="fused")==bool(args.refs)
    (worker if args.worker else plan)(args,cases(n),rank)

if __name__=="__main__":main()
