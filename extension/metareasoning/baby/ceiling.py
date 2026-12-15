"""Post hoc diagnostic on empirical optima. Never used to select a policy."""
import json
from sensing import ROOT, load, fit, deploy, UNIT, LEVELS
import numpy as np


def ceilings(z,y,name):
    fixed = fit(z,y,mode='clock')[0] // UNIT
    base = fit(z,y,mode='initial')[0] // UNIT
    full = fit(z,y,mode='always')[0] // UNIT
    oracle = int(y.max(axis=1).sum())
    assert fixed<=base<=full<=oracle
    # Dinkelbach's ratio step on a finite set. With C hits by the initial
    # optimum, maximize (hits-C)/queries. The starting price is zero.
    gain,reads = 0,1
    while True:
        # Scale all labels by the previous number of queries so the
        # optimization at price gain/reads uses exact integers.
        v,plan = fit(z,y*reads,price=gain*UNIT)
        if v==base*reads*UNIT:
            break
        path,count,_,_ = deploy(plan,z)
        new_gain = int(y[np.arange(len(y)),path].sum())-base
        new_reads = int(count.sum())
        assert new_reads > 0 and new_gain*reads>gain*new_reads
        gain,reads = new_gain,new_reads
    return dict(level=name,n=len(y),clock=fixed,initial=base,history=full,
                hindsight=oracle,max_extra_per_read=gain/reads,
                numerator=gain,denominator=reads)


if __name__=='__main__':
    out={}
    for f in ['inputs/fresh_fit.npz','heldout.npz','inputs/fresh_test.npz']:
        z,y,_ = load(f)
        out[f]=[ceilings(a,b,name) for a,b,name in zip(z,y,LEVELS)]
    (ROOT/'ceiling.json').write_text(json.dumps(out,indent=2)+'\n')
