"""Descriptive effect of the last available signal time on the fitted-sample optimum."""
from pathlib import Path
import gzip
import json
import numpy as np
from prefix import train_prefix, codes
from audit_search import solve


def freeze(z,k):
    out=z.copy()
    out[:,k+1:]=z[:,k:k+1]
    return out


def run():
    out={}
    nav=np.load('babyai/fresh_test.npz')
    curves=[]
    for x,y in zip(nav['x'],nav['y']):
        z=codes(x)
        curves.append([int(y.sum(0).max())]+[train_prefix(freeze(z,k),y)[-1] for k in range(5)])
    out['navigation']=np.sum(curves,axis=0).tolist()
    out['levels']=curves
    for task,cut in [('cap5',37),('cycle7',28)]:
        rows=json.loads(gzip.decompress(Path('math/'+task+'_new.json.gz').read_bytes()))
        y=np.array([[len(s) for s in r['solutions']] for r in rows])
        z=np.array([r['prefix'] for r in rows])[:,:,1]>=cut
        out[task]=[int(y.sum(0).max())]+[int(round(len(y)*solve(freeze(z,k),y))) for k in range(5)]
    for curve in curves+[out['cap5'],out['cycle7']]:
        assert min(np.diff(curve))>=0
    return out


if __name__=='__main__':
    results=run()
    print(results)
    Path('timing.json').write_text(json.dumps(results,indent=2)+'\n')
