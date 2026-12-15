"""Fresh replication, run inside queens/. Archive sufficient joint outcome counts."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import binomtest

SAMPLES = [(16,1000000,500000),(12,2000000,100000),(20,3000000,100000),(24,4000000,100000)]


def evaluate(hist):
    h = np.asarray(hist)
    assert h.shape == (16,) and (h >= 0).all()
    n = int(h.sum())
    trigger, early, late, never = ((np.arange(16) >> i) & 1 for i in (3,2,1,0))
    a = int(h @ trigger)
    out = dict(n=n, activated=a, counts=h.tolist(), early=int(h@early))
    for name, base in [('late', late), ('never',never)]:
        d = trigger * (early-base)
        plus, minus = int(h[d==1].sum()), int(h[d==-1].sum())
        draws = np.random.default_rng(331).multinomial(n, np.array([plus,minus,n-plus-minus])/n, 50000)
        ci = np.quantile(100*(draws[:,0]-draws[:,1])/n,[.0125,.9875])
        out[name] = dict(baseline=int(h@base), policy=int(h@(base+d)), rescues=plus,
                         losses=minus, gain_pp=100*(plus-minus)/n, ci_pp=ci.tolist(),
                         paired_p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.)
    assert int(h @ (trigger*(never-late))) == (out['late']['policy']-out['late']['baseline']
                                                -out['never']['policy']+out['never']['baseline'])
    return out


def main():
    subprocess.run(['sha256sum','-c','replication.sha256'],check=True)
    results={}
    with TemporaryDirectory() as tmp:
        exe = tmp+'/check'
        subprocess.run(['g++','-std=c++17','-O3','replicate.cpp','-o',exe],check=True)
        for size,first,count in SAMPLES:
            data = subprocess.check_output([exe,str(size),str(first),str(count)])
            item = evaluate(list(map(int,data.split())))
            assert item['n']==count
            results[size]=item
            print(size,item,flush=True)
    Path('replication.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
