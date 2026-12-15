"""Descriptive one-bit audit of the five frozen mathematical replications."""
import json
import gzip
from pathlib import Path
import numpy as np


def solve(bits, y):
    # Keep continuous utility throughout the recursion.
    assert bits.shape == (len(y),5) and y.shape[1] == 6
    def visit(rows,t):
        if t == 5:
            return y[rows,t].sum()
        value=0.
        for bit in (False,True):
            group=rows[bits[rows,t]==bit]
            if len(group):
                value+=max(y[group,t].sum(),visit(group,t+1))
        return value
    return visit(np.arange(len(y)),0)/len(y)


def describe(bits,y,choices):
    hit=np.where(bits.any(1),bits.argmax(1),5)
    np.testing.assert_array_equal(hit,choices)
    scores=dict(clock=y.mean(0).max(),initial=solve(np.repeat(bits[:,[0]],5,axis=1),y),
                prefix=solve(bits,y),oracle=y.max(1).mean(),reactive=y[np.arange(len(y)),hit].mean())
    a,b,c,d,e=scores.values()
    assert a<=b+1e-12 and max(b,e)<=c+1e-12 and c<=d+1e-12
    return scores


def main():
    out={}
    for task,cut in [('cap5',37),('cycle7',28)]:
        rows=json.loads(gzip.decompress(Path('math/'+task+'_new.json.gz').read_bytes()))
        y=np.array([[len(s) for s in r['solutions']] for r in rows])
        bits=np.array([r['prefix'] for r in rows])[:,:,1]>=cut
        out[task]=describe(bits,y,[r['choices']['reactive'] for r in rows])
    data=np.load('geometry/fresh_constructions.npz')
    choices=np.loadtxt('geometry/fresh_choices.csv',delimiter=',',skiprows=1,dtype=int)
    for j,cut in enumerate([8,8,4]):
        a=data[str(j)]
        y=a[:,:,20]/a[:,:,21]
        bits=a[:,5,3:20:4]<=cut
        bits[:,0]=False
        out[str(j)]=describe(bits,y,choices[choices[:,0]==j,-2])
    Path('search_bounds.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    main()
