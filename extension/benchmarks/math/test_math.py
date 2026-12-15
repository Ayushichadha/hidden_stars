import gzip
import json
import unittest
import numpy as np
from run_math import ROOT, TASKS, SPLITS, evaluate, fit, policy, simulate, tables, verify


class TestMath(unittest.TestCase):
    def test_reject(self):
        for task,ids in [('cap5',[0,1,2]),('cycle7',[0,6]),('cycle7',[1,1]),('cap5',[243])]:
            with self.assertRaises(ValueError):
                verify(task,ids)
        self.assertEqual(verify('cap5',[0,1,3]),3)
        self.assertEqual(verify('cycle7',[0,2,4]),3)

    def test_prefix(self):
        rng = np.random.default_rng(731)
        x = rng.normal(size=(60,5,5))
        y = rng.normal(size=(60,6))
        for kind,h in [('reactive',0),('learned',fit(x,y,10))]:
            c = policy(x,kind,h)
            for t in range(4):
                changed = x.copy()
                changed[:,t+1:] = rng.normal(size=changed[:,t+1:].shape)
                np.testing.assert_array_equal(c<=t, policy(changed,kind,h)<=t)

    def test_evidence(self):
        summary = json.loads((ROOT/'summary.json').read_text())
        for k,task in enumerate(TASKS):
            tab = tables(task)
            rows = json.loads(gzip.decompress((ROOT/(task+'.json.gz')).read_bytes()))
            old = [r['choices'] for r in rows['test']]
            for s,(offset,n) in SPLITS.items():
                start = 27000000+k*10000+offset
                self.assertEqual([r['seed'] for r in rows[s]],list(range(start,start+n)))
                for r in rows[s][:2]:
                    self.assertEqual(simulate(task,tab,r['seed']),{a:b for a,b in r.items() if a!='choices'})
            self.assertEqual(evaluate(task,rows),summary[task])
            self.assertEqual(old,[r['choices'] for r in rows['test']])


if __name__ == '__main__':
    unittest.main()
