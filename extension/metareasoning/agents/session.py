"""Interactor for ASTRA. No terminal labels available to this interface."""
import random,json,gzip,sys,functools
from pathlib import Path
import numpy as np
from worker import tables,refill
ROOT=Path(__file__).resolve().parent
TASK=['cap5','cycle7']
N=1024
PRICE=.01
def symbol(v,k):return 'LEH'[int(v>=(37,28)[k])+int(v>(37,28)[k])]
@functools.lru_cache(None)
def data(k):
    train=json.loads(gzip.decompress((ROOT/(TASK[k]+'.json.gz')).read_bytes()))
    return np.array([[symbol(v,k) for v in a] for a,b in train]),np.array([b for a,b in train])
def actions(t):
    return ['K'+str(i) for i in range(t,6)]+['Q'+str(i) for i in range(t+1,5)]
@functools.lru_cache(None)
def advise(k,h):
    z,y=data(k)
    ids=np.ones(len(z),bool)
    for t,c in enumerate(h):
        if c!='-':ids &= z[:,t]==c
    n=int(ids.sum())
    t=len(h)-1
    if not n:return 'K'+str(t),0.
    choices={a:float(y[ids,int(a[1])].sum()) for a in actions(t) if a[0]=='K'}
    for j in range(t+1,5):
        choices['Q'+str(j)]=sum(advise(k,h+'-'*(j-t-1)+c)[1] for c in 'LEH')-PRICE*n
    a=max(choices,key=lambda v:round(choices[v],9))
    return a,choices[a]
def panel():
    out=[]
    for k in (0,1):
        z,y=data(k)
        for c in 'LEH':
            a=y[z[:,0]==c];d=a[:,0]-a[:,5]
            out.append((TASK[k],c,len(a),int((d<0).sum()),int((d>0).sum())))
    return out
@functools.lru_cache(None)
def board(k):return tables(TASK[k])
def seed(k,i):return 93500000+10000*k+i
@functools.lru_cache(None)
def prefix(k,i,t):
    rng=random.Random(seed(k,i))
    b=board(k);m=len(b[0])
    return symbol(max(len(refill(TASK[k],b,rng.sample(range(m),m))) for j in range(1+4*t)),k)
def groups(arm,old,pref=prefix):
    # Replay from committed paths. For each case only compute the latest requested bit.
    states={(k,i):(0,'') for k in (0,1) for i in range(N)}
    paths={}
    for step in range(6):
        if not states:
            assert step==len(old)
            return [],paths
        t=min(v[0] for v in states.values())
        g={}
        for (k,i),(j,h) in states.items():
            if j!=t:continue
            h+='-'*(t-len(h))+('X' if arm=='A' else pref(k,i,t))
            tag=h[-1] if arm=='C' else h
            g.setdefault((k,tag),[]).append((i,h))
        keys=sorted(g)
        view=[]
        for k,tag in keys:
            row=[TASK[k],t,tag,len(g[k,tag])]
            if arm=='F':row.append(advise(k,tag)[0])
            view.append(row)
        if step==len(old):return view,paths
        rec=old[step]
        assert rec['cards']==view and len(rec['actions'])==len(keys)
        for (k,tag),act in zip(keys,rec['actions']):
            assert act in actions(t) and (arm not in 'AB' or act[0]=='K')
            for i,h in g[k,tag]:
                if act[0]=='K':
                    del states[k,i]
                    paths[k,i]=(int(act[1]),len(h.replace('-',''))-1,h)
                else:states[k,i]=(int(act[1]),h)
    raise AssertionError
def main():
    sid=sys.argv[1];arm=sid[0]
    assert sid in [a+r for a in 'ABCDEF' for r in '12']
    f=ROOT/(sid+'.json')
    rec=json.loads(f.read_text()) if f.exists() else []
    view,_=groups(arm,rec)
    if len(sys.argv)>2:
        assert len(sys.argv)==4 and view and 2<len(sys.argv[3])<=320
        rec.append(dict(cards=view,actions=sys.argv[2].split(','),reason=sys.argv[3]))
        view,_=groups(arm,rec)
        f.write_text(json.dumps(rec,indent=2)+'\n')
    elif not rec and arm in 'EF':
        print('Development failure memory [task,starting bin,N, immediate repair lost to never,never lost to immediate repair]',panel())
    print('Cards [task, time, observed bins, count'+(', DP recommendation' if arm=='F' else '')+']')
    print(view if view else 'COMPLETE')
if __name__=='__main__':main()
