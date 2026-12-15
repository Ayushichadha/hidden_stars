"""Read-only checks of the feedback experiment and sealed evidence."""
import json
import unittest
import numpy as np
from feedback import (PAIRS, TASKS, N, analyze, bootstrap, check_manifest,
                      decide, paired, read, tables)


class TestFeedback(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(len(set(PAIRS)),36)
        self.assertEqual(sum(i==j for i,j in PAIRS),6)
        y = np.arange(30).reshape(5,6)
        bit = np.array([1,0,1,0,0])
        t = np.array([0,1,0,3,5])
        v,d = paired(y,bit,t)
        for i in range(len(t)):
            self.assertEqual(v[i],y[i,t[i]])
            for j,p in enumerate(PAIRS):
                self.assertEqual(d[i,j],y[i,t[i]]-y[i,p[bit[i]]])

    def test_bootstrap_sign(self):
        # Two repeated categories. Artificial draws select one or the other.
        class Fake:
            def multinomial(self,n,p,size):
                np.testing.assert_allclose(p,[.5,.5])
                return np.array([[4,0],[0,4],[2,2]])
        d = np.array([[0,3],[0,3],[4,1],[4,1]])
        np.testing.assert_array_equal(bootstrap(d,Fake(),3),[1,2,0])

    def test_sealed(self):
        check_manifest()
        records = read('actions.json.gz')
        all_seeds = set()
        for task,(start,h) in TASKS.items():
            rows = records[task]
            self.assertEqual([s for s,b,t in rows],list(range(start,start+N)))
            self.assertTrue(all((t==0)==bool(b) for s,b,t in rows))
            all_seeds.update(s for s,b,t in rows)
            tab = tables(task)
            for a in rows[::257]:
                self.assertEqual(a,decide(task,tab,a[0],h))
        self.assertEqual(len(all_seeds),2*N)

    def test_full_replay(self):
        summary = read('summary.json')
        self.assertEqual(summary, json.loads(json.dumps(analyze())))
        for task,r in summary['tasks'].items():
            self.assertEqual(r['checked'],6*N)
            self.assertEqual(sum(r['online_counts']),N)
            self.assertEqual(r['lower'],min(rule['lower'] for rule in r['rules']))
            for i,j in enumerate(range(0,36,7)):
                self.assertEqual(r['clocks'][i],r['rules'][j]['mean'])


if __name__ == '__main__':
    unittest.main()
