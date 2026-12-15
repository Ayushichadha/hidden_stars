"""Run with python -m unittest -v test_control inside control/."""
import numpy as np
import unittest
import json
from pathlib import Path
import sys
import itertools
from generate import randomness, SIZES, LEVELS, BUDGETS
from analyze import fit, deploy, evaluate
from replicate import metrics
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'autoresearch'))
from loop import proposal, score
from probes14 import _metric


def scalar(n,test,idx):
    x,j,eps=randomness(n,test)
    x=x[idx]
    def value(x):
        return _metric(25,x) if n==25 else score(36,x)
    def step(x,s,t,action):
        z=eps[t,idx]
        if n==25:
            y=x+.23*z if action else z
        else:
            y=proposal(36,x,j[t,idx],z,action)
        q=value(y)
        return (y,q) if q>s else (x,s)
    s=value(x)
    data=[]
    for t in range(241):
        if t in (LEVELS if test else [0,240]):
            groups=[]
            for h in BUDGETS:
                states=[(x,s)]
                for a in range(6):
                    y,v=states[a//2]
                    first=240+(a>=2)*(h//2)
                    for k in range(first,first+h//2):
                        y,v=step(y,v,k,a%2)
                    states.append((y,v))
                groups.append([r[1] for r in states])
            data.append(groups)
        if t<240:
            x,s=step(x,s,t,False)
    return np.stack(data,axis=1)


class Control(unittest.TestCase):
    def test_scalar(self):
        for n in SIZES:
            data=np.load(f'study{n}.npz')
            for name in ('train','test'):
                for idx in (0,73):
                    expected=scalar(n,name=='test',idx)
                    np.testing.assert_allclose(expected,data[name][:,:,idx],rtol=0,atol=1e-12)

    def test_no_future_leakage(self):
        for task,fits in json.loads(Path('fits.json').read_text()).items():
            for budget,rule,u in zip(BUDGETS,fits,np.load(f'study{task}.npz')['test']):
                actions=np.load(f'actions{task}_{budget}.npz')
                for level,z in enumerate(u):
                    path,asks=deploy(rule,z,.001)
                    np.testing.assert_array_equal(path,actions['paid'][level])
                    altered=z.copy()
                    altered[:,3:]=-50
                    altered[np.arange(len(z)),2-path//2]=-50
                    altered[~asks,1:3]=-50
                    observed=deploy(rule,altered,.001)
                    np.testing.assert_array_equal(path,observed[0])
                    np.testing.assert_array_equal(asks,observed[1])

    def test_training_optimum(self):
        for n in SIZES:
            for train in np.load(f'study{n}.npz')['train']:
                u=train.reshape(-1,7)
                policy=fit(train)
                bins=np.searchsorted(policy['cuts'],u[:,0])
                for c in (0,.001,.005):
                    plan,buy=deploy(policy,u,c)
                    v=u[np.arange(len(u)),3+plan]-c*buy
                    for b in range(4):
                        rows=u[bins==b]
                        candidates=rows[:,3:].mean(0).tolist()
                        for a in (0,1):
                            bit=(rows[:,1+a]>np.median(rows[:,1+a])).astype(int)
                            for f in itertools.product([0,1],repeat=2):
                                j=3+2*a+np.take(f,bit)
                                candidates.append(rows[np.arange(len(rows)),j].mean()-c)
                        self.assertAlmostEqual(v[bins==b].mean(),max(candidates))

    def test_replicated_means(self):
        data=np.load('replication.npz')
        vals=[]
        for train,test in zip(data['train'],data['test']):
            rule=fit(train)
            vals.append(np.stack([metrics(rule,u) for u in test]))
        saved=json.loads(Path('replication.json').read_text())
        np.testing.assert_allclose(np.mean(vals,axis=(0,1)),list(saved['mean'].values()),atol=1e-12)


if __name__=='__main__':
    unittest.main()
