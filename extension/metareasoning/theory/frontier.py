"""Exact empirical envelopes of all nonnegative linear sensing prices.
Each line (q,r) is total paid observations and total integer reward.
No clocks, outcomes or decisions from evaluation data enter fitted policies.
"""
from fractions import Fraction
from pathlib import Path
import gzip
import json
import numpy as np


def envelope(lines):
    """Upper envelope of r-c*q for c>=0. Use fewer reads at ties."""
    keep = []
    for q,r in sorted(set(lines), key=lambda a:(-a[0],-a[1])):
        if keep and q == keep[-1][1]:
            continue
        while keep:
            c0, last_q, last_r = keep[-1]
            c = Fraction(last_r-r,last_q-q)
            if c > c0:
                break
            keep.pop()
        keep.append((c if keep else Fraction(0), q, r))
    return keep


def add(parts):
    """Sum envelopes by sweeping their price changes together."""
    q = r = 0
    shifts = {}
    for curve in parts:
        q += curve[0][1]
        r += curve[0][2]
        for (_,a,b), (c,u,v) in zip(curve,curve[1:]):
            x,y = shifts.get(c,(0,0))
            shifts[c] = (x+u-a,y+v-b)
    out = [(Fraction(0),q,r)]
    for c,(a,b) in sorted(shifts.items()):
        q += a
        r += b
        out.append((c,q,r))
    return out


def frontier(z,y):
    """At time zero reveal z for free. Negative codes indicate absorption."""
    z,y = np.asarray(z),np.asarray(y)
    n,h = z.shape
    if y.shape != (n,h+1) or n==0 or h==0 or y.dtype.kind not in 'iu':
        raise ValueError('integer utilities and at least one initial boundary required')
    def solve(ix,t):
        stop = [(Fraction(0),0,int(y[ix,t].sum()))]
        if t==h:
            return stop
        ended = z[ix,t] < 0
        dead,live = ix[ended],ix[~ended]
        if not np.all(y[dead,t:] == y[dead,h,None]):
            raise ValueError('all remaining outcomes must agree after termination')
        if not len(live):
            return stop
        def decide(ids):
            return envelope([(0,int(y[ids,t].sum()))]+[(q,r) for _,q,r in solve(ids,t+1)])
        groups = (live[z[live,t]==a] for a in np.unique(z[live,t]))
        bought = add([decide(group) for group in groups])
        lines = [(q+(len(live) if t else 0),r) for _,q,r in bought]
        if t:
            lines.extend((q,r) for _,q,r in decide(live))
        offset = int(y[dead,h].sum())
        return envelope((q,r+offset) for q,r in lines)
    return solve(np.arange(n),0)


def summary(curve,n):
    return dict(n=n,break_even=str(curve[-1][0]),segments=[
        dict(from_price=str(c), total_reads=q,total_reward=r,
             mean_reads=q/n,mean_reward=r/n) for c,q,r in curve])


if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parent
    sys.path.insert(0,str(root.parent/'cap'))
    import policy
    sys.path.insert(0,str(root.parent/'baby'))
    import sensing
    with gzip.open(root.parent/'cap/train.json.gz') as f:
        x,y=policy.data(json.load(f))
    lines=frontier(x,y)
    for c in policy.COSTS:
        assert abs(max(r-c*q for _,q,r in lines)/len(y)-policy.fit(x,y,c)[1])<1e-9
    report={'cap_train':summary(lines,len(y))}
    with gzip.open(root.parent/'cap/test.json.gz') as f:
        x,y=policy.data(json.load(f))
    report['cap_heldout']=summary(frontier(x,y),len(y))
    for tag,file in [('train','inputs/fresh_fit.npz'),('archive','inputs/fresh_test.npz'),('heldout','heldout.npz')]:
        if tag=='heldout' and not (root.parent/'baby'/file).exists():
            continue
        z,y,_=sensing.load(file)
        parts=[]
        for a,b in zip(z,y):
            lines=frontier(a,b)
            for price in sensing.COSTS:
                assert max(sensing.UNIT*r-price*q for _,q,r in lines)==sensing.fit(a,b,price)[0]
            parts.append(lines)
        report['baby_'+tag]=summary(add(parts),len(y)*len(y[0]))
    (root/'frontier.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
