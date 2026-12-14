"""The A2 one-node CP matrix, confirmed ten head counts."""
from decimal import Decimal
import steady

HEADS = (20,28,32,40,56,60,64,80,84,96)

def cases(n):
    assert n in (2,4,8)
    jobs = []
    for h in HEADS:
        for t in (2048,4096,8192,16384):
            suite="16k" if t==16384 else "main"
            for layout in ("dense","packed"):
                name=f"A2-N1-P{n}-H{h}-L{t//1024}K-{layout}"
                size=t*n
                edges=[0,size] if layout=="dense" else [0,size//16,3*size//16,13*size//16,size]
                jobs.append((suite,dict(case=name,matrix="matrix_16k.csv" if suite=="16k" else "matrix.csv",
                      nodes=1,cp=n,soc="A2",hv=h,tokens=t,layout=layout,cu=" ".join(map(str,edges)),
                      target_ratio=Decimal(1)/3)))
    ref=steady.cases(n)
    assert len(jobs)==len(ref)==80
    for (s,left),(suite,right) in zip(ref,jobs):
        assert s==suite and all(left[k]==v for k,v in right.items() if k!="target_ratio")
    return jobs


if __name__=="__main__":
    rows=[(s,c["case"]) for n in (2,4,8) for s,c in cases(n)]
    assert len(set(rows))==240
    print(HEADS, sum(s=="main" for s,_ in rows),sum(s=="16k" for s,_ in rows))
