"""Vectorized replication of two search workers; run from this directory."""
from pathlib import Path
import numpy as np
import time
SIZES = [25, 12, 26, 32]
BUDGETS = [12,24]
LEVELS = [0, 12, 48, 120, 240]


def objective(n,x):
    if n==25:
        a,b,p,q,r=np.exp(x.T)
        radius=np.hypot(a,b)/2
        M=np.zeros((len(x),3,3))
        M[:,0,0]=M[:,1,1]=M[:,2,2]=p
        M[:,0,1]=q*a
        M[:,1,2]=q*b
        M[:,0,2]=r*a*b
        return np.linalg.norm(M,2,axis=(1,2))/(p+q*radius+r*radius**2)
    u,v=x.transpose(2,0,1)
    d=(u[:,:,None]-u[:,None,:])**2+(v[:,:,None]-v[:,None,:])**2
    d[:,np.arange(n),np.arange(n)]=np.inf
    edge=np.minimum(np.minimum(u,v),np.minimum(1-u,1-v))
    return (np.minimum(.5*np.sqrt(d.min(axis=2)),edge)*(1-1e-12)).sum(axis=1)


def step(n,x,s,j,eps,fine):
    if n==25:
        y=x+.23*eps if fine else eps
    else:
        y=x.copy()
        ix=np.arange(len(x)),j
        y[ix]=np.clip(x[ix]+(.026 if fine else .26)*eps,.001,.999)
    v=objective(n,y)
    good=v>s
    z=x.copy()
    z[good]=y[good]
    return z,np.maximum(s,v)


def randomness(n,test):
    g=np.random.default_rng(20270000+n*100+int(test))
    k=1024 if test else 512
    x=g.normal(size=(k,5)) if n==25 else g.uniform(.04,.96,(k,n,2))
    j=g.integers(n,size=(264,k))
    eps=g.normal(size=(264,k,5 if n==25 else 2))
    return x,j,eps


def build(n,test):
    x,j,eps=randomness(n,test)
    s=objective(n,x)
    levels=LEVELS if test else [0,240]
    trials=[]
    for t in range(241):
        if t in levels:
            records=[]
            for budget in BUDGETS:
                states=[(x,s)]
                for idx in range(1,7):
                    y,v=states[(idx-1)//2]
                    h=budget//2
                    first=240+(idx>=3)*h
                    for k in range(first,first+h):
                        y,v=step(n,y,v,j[k],eps[k],(idx-1)%2)
                    states.append((y,v))
                records.append(np.stack([r[1] for r in states],axis=-1))
            trials.append(records)
        if t<240:
            x,s=step(n,x,s,j[t],eps[t],False)
    # budget, level, start, node (root, A, B, AA, AB, BA, BB)
    arr=np.array(trials).transpose(1,0,2,3)
    assert np.isfinite(arr).all()
    assert np.all(arr[...,1:]>=arr[...,[0,0,1,1,2,2]])
    return arr


if __name__=='__main__':
    for n in SIZES:
        t=time.time()
        train=build(n,False)
        test=build(n,True)
        np.savez_compressed(f'study{n}.npz',train=train,test=test)
        print(n, time.time()-t,flush=True)
