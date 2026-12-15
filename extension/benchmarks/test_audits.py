"""Independent checks for aggregate evidence used in the paper."""
import csv
import itertools
import json
from pathlib import Path
import unittest
import numpy as np
from audit_search import solve
from bounds import upper
from prefix import codes, audit


class EvidenceTests(unittest.TestCase):
    def test_continuous(self):
        rng=np.random.default_rng(734)
        bits=np.array([[0,0,0,1,1],[0,1,1,1,1],[0,0,0,1,1]],bool)
        y=rng.random((3,6))
        feasible=[]
        for a,b in itertools.product(range(6),repeat=2):
            # Time 0 is the only common node across both branch types.
            if (a==0)==(b==0):
                feasible.append(y[0,a]+y[1,b]+y[2,a])
        self.assertAlmostEqual(solve(bits,y),max(feasible)/3)

    def test_audits(self):
        raw=np.load('babyai/fresh_test.npz')
        x,y=raw['x'],raw['y']
        data=json.loads(Path('bounds.json').read_text())['fresh']
        self.assertEqual([sum(a[k] for a in data['details']) for k in
                          ['constant','initial','prefix','full','oracle']],[5243,5251,5266,5923,6198])
        self.assertEqual(sum(int((np.unique(v.reshape(len(v),-1),axis=0,return_counts=True)[1]==1).sum())
                             for v in x),6749)
        for z,u,d in zip(x,y,data['details']):
            self.assertEqual(audit(codes(z),u)['prefix'],d['prefix'])
        v=upper(5266/8000-data['reference'],np.mean(y.max(2)!=y.min(2)),8000)
        self.assertAlmostEqual(v['upper'],.026095379409687522)
        self.assertLess(upper(.1,.1,8000)['upper'],upper(.1,.2,8000)['upper'])

    def test_recorded_choices(self):
        raw=np.load('babyai/fresh_test.npz')
        y=raw['y']
        stats=json.loads(Path('confirmation.json').read_text())
        with open('confirmation.csv') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),40000)
        self.assertEqual(len({(r['level'],r['fit'],r['seed']) for r in rows}),40000)
        for key in ('trees','prefix','clock','door','frontier','raw','reactive','fitclock'):
            vals=np.array([y[int(r['level']),int(r['seed'])%100000-60000,int(r[key])//8] for r in rows])
            self.assertAlmostEqual(vals.mean(),stats[key]['rate'])

    def test_cutoff(self):
        import timing
        actual=timing.run()
        self.assertEqual(actual,json.loads(Path("timing.json").read_text()))
        for task,increments in [('cap5',[7,86,24,6,3]),('cycle7',[12,66,9,14,0]),
                                ('navigation',[8,7,4,4,0])]:
            self.assertEqual(np.diff(actual[task]).tolist(),increments)

    def test_agents(self):
        with open('alf/choices.csv') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(sum(r['agent']==r['repeat'] for r in rows),129)
        self.assertEqual([sum(r[k]=='2' for r in rows) for k in ('agent','repeat')],[17,18])
        self.assertEqual([sum(min(int(r['steps'+str(k)]) for k in (0,2,4,6,8,50))<=n
                         for r in rows) for n in (12,20,50)],[130,134,134])


if __name__=='__main__':
    unittest.main()
