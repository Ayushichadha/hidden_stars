"""Fresh paired train/test replications for the selected size and budget."""
import numpy as np
import json
import csv
from pathlib import Path
from scipy.stats import t
from generate import step,objective
from analyze import fit,deploy
N=32


def rows(seed,test):
    g=np.random.default_rng(seed)
    k=256 if test else 512
    x=g.uniform(.04,.96,(k,12,2))
    j=g.integers(12,size=(264,k))
    eps=g.normal(size=(264,k,2))
    s=objective(12,x)
    levels=[12,48,120] if test else [0,240]
    out=[]
    for i in range(max(levels)+1):
        if i in levels:
            states=[(x,s)]
            for a in range(6):
                y,v=states[a//2]
                begin=240+12*(a>=2)
                for b in range(begin,begin+12):
                    y,v=step(12,y,v,j[b],eps[b],a%2)
                states.append((y,v))
            out.append(np.stack([r[1] for r in states],axis=-1))
        if i<max(levels):
            x,s=step(12,x,s,j[i],eps[i],False)
    return np.stack(out)


def metrics(rule,u):
    p,q=deploy(rule,u,.001)
    bins=np.searchsorted(rule['cuts'],u[:,0])
    initial=np.array([r['fixed'] for r in rule['groups']])[bins]
    cut,a,b=rule['real']
    real=np.where(u[:,0]<=cut,a,b)
    y=u[:,3:]
    gross=y[np.arange(len(y)),p]
    net=gross-.001*q
    shuffled=gross.copy()
    for j in np.unique(bins):
        mask=bins==j
        freqs=np.bincount(p[mask],minlength=4)/mask.sum()
        shuffled[mask]=y[mask]@freqs
    return np.array([q.mean(),net.mean(),net.mean()-y[np.arange(len(y)),initial].mean(),
        net.mean()-y[np.arange(len(y)),real].mean(),(gross-shuffled).mean()])


def analyze(train,test):
    stats=[]
    for a,b in zip(train,test):
        rule=fit(a)
        stats.append(np.stack([metrics(rule,row) for row in b]).mean(axis=0))
    m=np.stack(stats)
    names=['query_rate','net','vs_initial','vs_real','vs_permuted']
    with open('replicates.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(names)
        w.writerows(m)
    half=t.ppf(1-.025/3,N-1)*m.std(0,ddof=1)/np.sqrt(N)
    out=dict(mean=dict(zip(names,m.mean(0))),nonempty=int((m[:,0]>0).sum()),
        limits={names[i]:[m[:,i].mean()-half[i],m[:,i].mean()+half[i]] for i in range(2,5)})
    Path('replication.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    import sys
    if '--generate' in sys.argv:
        train=[]
        test=[]
        for i in range(N):
            train.append(rows(202712000+2*i,False))
            test.append(rows(202712001+2*i,True))
        np.savez_compressed('replication.npz',train=train,test=test)
    d=np.load('replication.npz')
    analyze(d['train'],d['test'])
