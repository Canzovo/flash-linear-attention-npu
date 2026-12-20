from random import Random
def verify(n,w,boundaries):
    starts=sorted(boundaries|{0})
    first=[max(k for k in starts if k<=j) for j in range(n)]
    local={}
    for b in range(0,n,w):
        for k in range(w):
            tr={0:[b+k]}
            for d in range(w.bit_length()-1):
                step=1<<d
                mid=(k&-step)-1
                if k&step and first[b+k]<=b+mid:
                    left=local[b+mid]
                    lv=max([0]+[u+1 for u in range(d) if mid&(1<<u) and first[b+k]<b+(mid&-(1<<u))])
                    tr[d+1]=left[lv]+tr[max(tr)]
            local[b+k]=tr
            assert tr[max(tr)]==list(range(max(first[b+k],b),b+k+1))
    state={b:[] for b in range(0,n,w)}
    for phase in [0,1]:
        payload={}
        for b in range(0,n,w):
            for hop in ([1,2,3,4] if not phase else [4,8,12]):
                dest=b+hop*w
                end=b if phase else b+w
                beg=b-4*w if phase else b
                if dest<n and first[dest]<end:
                    data=state[b] if phase else local[end-1][max(local[end-1])]
                    payload[(dest,hop)]=(data, first[dest]>=beg)
        for b in range(0,n,w):
            full=True
            for hop in ([1,2,3,4] if not phase else [4,8,12]):
                start=b-hop*w
                if start>=0 and first[b]<start+(0 if phase else w):
                    assert full
                    data,only=payload.pop((b,hop))
                    assert only==(first[b]>=start-(4*w if phase else 0))
                    state[b]=data+state[b]
                    full=not only
        assert not payload
    for i in range(n):
        b=i//w*w
        entry=state[b] if first[i]<b else []
        if i>b and i>first[i]:entry=entry+local[i-1][max(local[i-1])]
        assert entry==list(range(first[i],i))
rng=Random(95)
total=0
for n in (16,32,64,128):
    for w in (8,):
        for cut in [{n//16,n*3//16,n*13//16}]+[{i} for i in range(n)]+[set(rng.sample(range(n),rng.randrange(1,12))) for _ in range(100)]:
            verify(n,w,cut);total+=1
print(total,'ordered symbolic tests passed')
