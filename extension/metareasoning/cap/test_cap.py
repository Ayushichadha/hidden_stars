import json
import unittest
from itertools import product
from pathlib import Path
import numpy as np

from analyze import analyze,audit,check_plan,read
from policy import COSTS,apply,data,deploy,fit
from run_math import simulate,tables

class ObservationControl(unittest.TestCase):
    def test_exact_small_example(self):
        # Two paid binary tests. Later readings are constant and cannot improve labels.
        x=np.array([[0,i,j,0,0] for i,j in product(range(2),repeat=2)])
        for seed in range(25):
            rng=np.random.default_rng(seed)
            y=rng.integers(0,5,size=(4,6))
            y[:,4:]=y[:,3:4]
            for c in [0,.1,.75]:
                pol,score=fit(x,y,c)
                # Independently enumerate second-stage possibilities under any partition.
                def best_second(ix):
                    options=[y[ix,t].sum() for t in [2,3]]
                    for low,high in product([2,3],repeat=2):
                        a=np.where(x[ix,2],high,low)
                        options.append(y[ix,a].sum()-len(ix)*c)
                    return max(options)
                ix=np.arange(4)
                groups=[ix[x[:,1]==b] for b in (0,1)]
                buy=sum(max(y[g,1].sum(),best_second(g)) for g in groups)-4*c
                best=max(y[:,0].sum(),y[:,1].sum(),best_second(ix),buy)
                self.assertAlmostEqual(score,best/4)
                t,q,_=deploy(pol,x)
                self.assertAlmostEqual((y[ix,t]-q*c).mean(),score)

    def test_prefix_only(self):
        x,y=data(read('train'))
        for c in COSTS:
            pol,score=fit(x,y,c)
            for row in product([0,1],repeat=5):
                t,h=apply(pol,row)
                for j in range(1,5):
                    if j>=len(h) or h[j]=='-':
                        modified=list(row)
                        modified[j]^=1
                        self.assertEqual(apply(pol,modified),(t,h))

    def test_cost_monotone_training(self):
        x,y=data(read('train'))
        prev=5.
        for c in COSTS:
            pol,total=fit(x,y,c)
            t,q,h=deploy(pol,x)
            self.assertAlmostEqual(total,(y[np.arange(len(x)),t]-q*c).mean())
            self.assertLessEqual(q.mean(),prev)
            prev=q.mean()

    def test_all_constructions(self):
        check_plan()
        rows=read('test')
        audit(rows)
        tab=tables('cap5')
        for row in rows[::317]:
            self.assertEqual(row,simulate('cap5',tab,row['seed']))

    def test_replay(self):
        out,policies,paths=analyze(read('train'),read('test'))
        self.assertEqual(json.loads(json.dumps(out)),json.loads(Path('results.json').read_text()))
        self.assertEqual(policies,json.loads(Path('policies.json').read_text()))
        self.assertEqual(paths,read('decisions'))

if __name__=='__main__':
    unittest.main()
