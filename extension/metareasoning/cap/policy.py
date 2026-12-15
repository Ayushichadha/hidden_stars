"""Empirical dynamic programming on known labels, then independent deployment."""
import numpy as np

COSTS=(0,.005,.01,.02,.03,.05,.10)

def fit(x,y,cost):
    """Tree nodes are indexed by observed history, including skips."""
    policy = {}
    def solve(h, ix, post=False):
        t=len(h)-1 if post else len(h)
        if len(ix)==0:
            policy[h+('!' if post else '')]='stop'
            return 0.
        if t==5:
            policy[h]='stop'
            return float(y[ix,t].sum())
        scores={'stop':float(y[ix,t].sum())}
        if post:
            scores['wait']=solve(h,ix)
        else:
            scores['wait']=solve(h+'-',ix)
            scores['buy']=sum(solve(h+str(b),ix[x[ix,t]==b],True) for b in [0,1])-cost*len(ix)
        policy[h+('!' if post else '')]=next(k for k,v in scores.items() if v>=max(scores.values())-1e-10)
        return max(scores.values())
    total=sum(solve(str(b),np.flatnonzero(x[:,0]==b),True) for b in [0,1])
    return policy,total/len(x)

def apply(policy,bits):
    h=str(int(bits[0]))
    trace=h
    for t in range(5):
        if t>0:
            op=policy[h]
            if op=='stop':
                return t,trace
            if op=='wait':
                h+='-'
                trace+='-'
                continue
            assert op=='buy'
            h+=str(int(bits[t]))
            trace=h
        if policy[h+'!']=='stop':
            return t,trace
    return 5,trace

def deploy(policy,x):
    decisions=[apply(policy,bits) for bits in x]
    t=np.array([a for a,_ in decisions])
    q=np.array([sum(b!='-' for b in h[1:]) for _,h in decisions])
    return t,q,[h for _,h in decisions]

def reactive(x):
    t=np.where(x.any(axis=1),x.argmax(1),5)
    return t,np.minimum(t,4)

def data(rows):
    x=np.array([[int(p[1]>=37) for p in r['prefix']] for r in rows])
    y=np.array([[len(s) for s in r['solutions']] for r in rows])
    return x,y
