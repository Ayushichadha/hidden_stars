"""Exact decision, cost and data-integrity checks without a simulator."""
import hashlib
import json
import random
import unittest

import numpy as np

import analyze as a

RAW = a.HERE/'raw'
SOURCE = a.HERE.parents[1] / 'metareasoning' / 'baby' / 'inputs'


def valid_trajectory(log):
    return all((p in range(8) and win in (0, 1) and 1 <= len(actions) <= 40
                and not (set(actions)-set('0125')) and (win or len(actions) == 40))
               for p, seed, win, actions in log)


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search_bytes, cls.search = a.read(RAW, 'search')
        cls.test_bytes, cls.test = a.read(RAW, 'holdout')

    def test_archive(self):
        self.assertEqual(hashlib.sha256(self.search_bytes).hexdigest(),
                         (RAW/'sealed.txt').read_text().strip())
        meta = json.loads((RAW/'manifest.json').read_text())
        for name, expected in meta['hashes'].items():
            folder = SOURCE if name in ('worker.py','collect.py') else a.HERE
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(), expected)
        for line in (a.HERE/'design.sha256').read_text().splitlines():
            expected, path = line.split()
            self.assertEqual(hashlib.sha256((a.HERE/path).read_bytes()).hexdigest(), expected)
        self.assertEqual(meta['levels'], ['BabyAI-'+s+'-v0' for s in a.LEVELS])

    def test_decisions(self):
        # Recover the exact expected log using only the seed contract, success
        # bits and prior-stage ranking. No dependency on the collection code.
        seen = {}
        pos = 0
        for l in range(4):
            for b in range(24):
                rng = random.Random(98710+100*l+b)
                priority = rng.sample(range(8),8)
                assigned = rng.sample(range(8),8)
                for method in rng.sample(a.METHODS,4):
                    row = self.search[pos]
                    pos += 1
                    self.assertEqual([l,b,method],[row[k] for k in ('level','block','method')])
                    self.assertEqual(len(row['log']),72)
                    self.assertGreater(min(row['cpu_ns'],row['elapsed_ns']),0)
                    self.assertTrue(valid_trajectory(row['log']))
                    active = list(range(8))
                    offset = 0
                    cap = 0
                    wins = [0]*8
                    schedule = [3,6,12] if method.startswith('halving') else [9]
                    self.assertEqual(len(schedule),len(row['stages']))
                    for n, stage in zip(schedule,row['stages']):
                        for candidate in active:
                            for i in range(cap,cap+n):
                                p,seed,win,actions = row['log'][offset]
                                offset += 1
                                self.assertEqual(candidate,p)
                                stream = assigned[p] if method.endswith('separate') else 0
                                self.assertEqual(seed,158000000+100000*l+1000*b+100*stream+i)
                                self.assertEqual(seen.setdefault((p,seed),(win,actions)),(win,actions))
                                wins[p] += win
                        cap += n
                        ordered = sorted((p for p in priority if p in active), key=lambda p:-wins[p])
                        self.assertEqual(stage,dict(n=cap,ranking=[[p,wins[p]] for p in ordered]))
                        active = ordered[:len(ordered)//2]
                    self.assertEqual(offset,72)
                    self.assertEqual(row['program'],ordered[0])
                    self.assertEqual(row['apparent'],wins[ordered[0]]/cap)
                    self.assertEqual(len({s for _,s,_,_ in row['log']}),
                                     72 if method.endswith('separate') else cap)
        self.assertEqual(pos,len(self.search))

    def test_holdout_and_control(self):
        used = {s for r in self.search for p,s,y,actions in r['log']}
        self.assertEqual(len(self.test),32)
        for j, row in enumerate(self.test):
            l, p = divmod(j,8)
            self.assertEqual((row['level'],row['program']),(l,p))
            self.assertTrue(valid_trajectory(row['log']))
            self.assertEqual(len(row['log']),320)
            self.assertGreater(min(row['cpu_ns'],row['elapsed_ns']),0)
            for i,(prog,seed,win,actions) in enumerate(row['log']):
                self.assertEqual(p,prog)
                self.assertNotIn(seed,used)
                self.assertEqual(seed,158050000+100000*l+i)
        # Match clock 40 to frontier and clock 0 to door.
        with np.load(SOURCE/'fresh_fit.npz') as data:
            best = data['y'].sum(1).argmax(1).tolist()
            self.assertEqual(best,[5,5,0,0])
            self.assertEqual([int(k == 0) for k in best],a.PREVIOUS)

    def test_diagnostic(self):
        import mechanism
        for line in (a.HERE/'diagnostic.sha256').read_text().splitlines():
            expected, path = line.split()
            self.assertEqual(hashlib.sha256((a.HERE/path).read_bytes()).hexdigest(), expected)
        y, _ = a.arrays(self.search, self.test)
        report = mechanism.variance(y)
        self.assertEqual(json.loads((RAW/'variance.json').read_text()), report)
        for i, name in enumerate(a.LEVELS):
            cov = np.cov(y[i].T)
            marginal = np.diag(cov).mean()*2
            paired = marginal-2*cov[np.triu_indices(8, 1)].mean()
            self.assertAlmostEqual(marginal, report[name]['separate'])
            self.assertAlmostEqual(paired, report[name]['paired'])

    def test_tables(self):
        from tables import tables
        self.assertIn(tables(RAW), (a.HERE/'README.md').read_text())

    def test_estimates(self):
        data, csv_text = a.run(RAW)
        self.assertEqual(json.loads((RAW/'summary.json').read_text()),data)
        self.assertEqual((RAW/'searches.csv').read_text(),csv_text)
        self.assertEqual(data['search']['episodes'],27648)
        self.assertEqual(data['holdout']['episodes'],10240)
        solves = {(r['level'],r['program']):sum(v[2] for v in r['log']) for r in self.test}
        difference = sum(solves[r['level'],r['program']] *
                         (1 if r['method'].endswith('shared') else -1)
                         for r in self.search)/(320*24*4*2)
        self.assertAlmostEqual(difference,data['contrasts']['shared_minus_separate']['mean'])


if __name__ == '__main__':
    unittest.main()
