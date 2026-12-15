"""Exact empirical best stopping value for a finite observable alphabet.
Symbols are integers, -1 means already terminated under the reference policy.
All later clocks have the same outcome if termination occurred before a boundary.
"""
import numpy as np


def codes(x):
    return np.where(x[...,0]<0,-1,2*(x[...,10]>=0)+(x[...,6]>=2))


def train_prefix(z,y,minimum=1):
    n,h=z.shape
    assert n and y.shape==(n,h+1) and minimum>=1
    clock=int(y.sum(0).argmax())
    rule={}

    def groups(rows,t,path):
        if t==h:
            return int(y[rows,h].sum())
        total=0
        for symbol in np.unique(z[rows,t]):
            ids=rows[z[rows,t]==symbol]
            name=path+(int(symbol),)
            if symbol<0:
                assert np.all(y[ids,t:]==y[ids,t,None])
                total+=int(y[ids,h].sum())
            elif len(ids)<minimum:
                total+=int(y[ids,max(clock,t)].sum())
            else:
                now=int(y[ids,t].sum())
                wait=groups(ids,t+1,name)
                rule[name]=now>wait
                total+=max(now,wait)
        return total

    value=groups(np.arange(n),0,())
    return clock,rule,value


def apply(model,z):
    clock,rule,_=model
    n,h=z.shape
    out=np.full(n,h)
    for i,row in enumerate(z):
        path=()
        for t,c in enumerate(row):
            if c<0: break
            path+=(int(c),)
            if path not in rule:
                out[i]=max(t,clock)
                break
            if rule[path]:
                out[i]=t
                break
    return out


def audit(z,y):
    fit=train_prefix(z,y)
    v=fit[-1]
    assert y[np.arange(len(y)),apply(fit,z)].sum()==v
    constant=int(y.sum(0).max())
    hindsight=int(y.max(1).sum())
    assert constant<=v<=hindsight
    return dict(n=len(y),constant=constant,prefix=v,oracle=hindsight,
                nodes=len(fit[1]),singleton_full_paths=int(sum(n==1 for n in np.unique(z,axis=0,return_counts=True)[1])))
