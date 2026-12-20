# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Read matched 8-root ablations. Pass the library and one or more result directories."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import statistics as st
import sys
from c3_report import tasks, MATRIX, write

lib, *runs = sys.argv[1:]
sha=hashlib.sha256(Path(lib).read_bytes()).hexdigest()
ranks=[]
data=[]
for run in runs:
    folder=Path(run)
    sched=[json.loads(r) for r in (folder/'ab-0.jsonl').read_text().splitlines()]
    cp=sched[0]['cp']
    ids=sorted(set(r['idx'] for r in sched))
    variants=sorted(set(r['v'] for r in sched))
    repeat=max(r['it'] for r in sched)
    pairs=[(r['idx'],r['v'],r['it']) for r in sched]
    assert repeat>=1 and 0 in variants and len(set(pairs))==len(pairs)==len(ids)*len(variants)*(repeat+1)
    time=defaultdict(list)
    for rank in range(cp):
        log=(folder/f'rank{rank}').read_text().splitlines()
        assert f'library {sha}' in log and f'validated {rank}' in log
        rows=[json.loads(r) for r in (folder/f'ab-{rank}.jsonl').read_text().splitlines()]
        trace=tasks(folder/f'profile{rank}')
        assert len(rows)==len(trace)==len(sched),(len(rows),len(trace),rank)
        known={}
        hist=Path(f'92{cp:03d}')/f'ab-{rank}.jsonl'
        if hist.exists():
            for p in hist.read_text().splitlines():
                r=json.loads(p)
                if r['v']==r['it']==0: known[r['idx']]=(r['inputs'],r['outputs'])
        for (i,v,t),row,task in zip(pairs,rows,trace):
            c=MATRIX[i]
            assert (i,v,t,rank,cp)==tuple(row[k] for k in ('idx','v','it','rank','cp'))
            sign=(row['inputs'],row['outputs'])
            assert row['match'] and known.setdefault(i,sign)==sign and row['route']==1
            main=row['main']
            assert main==(16 if c['heads']==32 else 24)
            name=task['Op Name']
            expected=('KdaCpScanI' if v==0 else 'KdaCpScanMR' if v==1 else f'KdaCpScanRev{v}')
            assert expected in name and f'ELi{main}ELNS_10PrepPolicyE{6 if main==16 else 0}E' in name,name
            us=float(task['Task Duration(us)'])
            assert us>0
            time[i,v,t].append(us)
            ranks.append(dict(idx=i,cp=cp,hv=c['heads'],tokens=c['tokens'],layout=c['layout'],v=v,iteration=t,rank=rank,us=us))
    for i in ids:
        c=MATRIX[i]
        base=st.median(max(time[i,0,t]) for t in range(1,repeat+1))
        for v in variants:
            times=[max(time[i,v,t]) for t in range(1,repeat+1)]
            use=st.median(times)
            data.append(dict(idx=i,cp=cp,hv=c['heads'],tokens=c['tokens'],layout=c['layout'],v=v,us=use,vs_doubling_pct=round((use/base-1)*100,4),hot_us=' '.join(map(str,times))))
    print(cp,ids,variants,repeat,len(sched)*cp)
print('validated',len(ranks))
write('C3_8root_cases.csv',data)
write('C3_8root_ranks.csv',ranks)
for cp in sorted(set(x['cp'] for x in data))+[0]:
    rows=[x for x in data if not cp or x['cp']==cp]
    print(cp,[(v,round(st.mean(x['us'] for x in rows if x['v']==v),2),sum(x['vs_doubling_pct']<0 for x in rows if x['v']==v)) for v in sorted(set(x['v'] for x in rows))])
