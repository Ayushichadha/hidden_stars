"""Check both numerical results and the information available to each policy."""
from itertools import product,combinations
import csv
import json
import unittest
import numpy as np
import design as d
import analyze
import recalibrate
import bayes
import timing

DATA = d.ROOT/'data'


def enumerate_calendars(x,u):
    """Independent bottom-up implementation using sums over prefix groups."""
    h = x.shape[1]
    k = x.max()+1
    totals = []
    for bits in product((False,True),repeat=h-1):
        times = [0]+[j for j in range(1,h) if bits[j-1]]
        code = np.zeros(len(x),int)
        for t in times:
            code = code*k+x[:,t]
        future = np.zeros(k**len(times))
        for q,t in reversed(list(enumerate(times))):
            choices = [np.bincount(code,utilities,minlength=len(future))
                       for utilities in u[:,t:,q].T]
            # At the final reading a terminal prediction is compulsory.
            if q+1<len(times):
                choices.append(future)
            future = np.max(choices,axis=0)
            if q:
                future = future.reshape(-1,k).sum(1)
            code //= k
        totals.append(future)
    return np.max(totals,axis=0).sum()


class Check(unittest.TestCase):
    def test_code_and_posterior(self):
        code = d.worker.CODE
        self.assertEqual(min(np.count_nonzero(a!=b) for a,b in combinations(code,2)),3)
        _,v = d.worker.batch(np.random.default_rng(118),100)
        p,c = bayes.posterior(v.sum(1),1.9)
        dist = ((v[:,None,:,:]-code[None,:,None,:])**2).sum((2,3))
        expected = np.exp(-dist/(2*1.9**2))
        np.testing.assert_array_equal(p,dist.argmin(1))
        np.testing.assert_allclose(c,expected.max(1)/expected.sum(1))

    def test_exact_solver(self):
        rng = np.random.default_rng(43)
        x = d.solver.histories(4,2)
        for i in range(20):
            u = rng.normal(size=(len(x),5,4))
            vals = {m:d.solver.fit(x,u,m) for m in d.METHODS}
            self.assertAlmostEqual(vals['calendar'][0],enumerate_calendars(x,u))
            self.assertLessEqual(vals['single'][0],vals['calendar'][0]+1e-7)
            self.assertLessEqual(vals['calendar'][0],vals['adaptive'][0]+1e-7)
            for best,policy in vals.values():
                t,q,_ = d.solver.run(policy,x)
                self.assertAlmostEqual(best,u[np.arange(len(t)),t,q].sum())

    def test_unobserved_bits(self):
        x = d.solver.histories(5,4)
        for policies in json.loads((DATA/'plans.json').read_text()).values():
            for key,tree in policies.items():
                timing.flatten(tree)
                t,q,mask = d.solver.run(tree,x)
                for j in range(1,5):
                    y = x.copy()
                    y[:,j] = (y[:,j]+1)%4
                    other = d.solver.run(tree,y)
                    keep = mask & (1<<(j-1)) == 0
                    for a,b in zip((t,q,mask),other):
                        np.testing.assert_array_equal(a[keep],b[keep])
                if key=='calendar':
                    for a in range(4):
                        paths = set(mask[x[:,0]==a])
                        longest = max(map(int,paths),key=int.bit_count)
                        assert all(m==0 or (longest & ((1<<int(m).bit_length())-1))==m
                                   for m in paths)

    def test_fits_and_certification(self):
        result = json.loads((d.ROOT/'results.json').read_text())
        for j,s in enumerate(d.SEEDS):
            p = json.loads((DATA/'plans.json').read_text())[str(s)]
            fit = np.load(DATA/f'fit{s}.npz')['counts']
            self.assertEqual(fit.sum(),d.FIT)
            a = d.table(fit)
            for m in d.METHODS:
                self.assertEqual(d.solver.fit(*a,m)[1],p[m])
            for cohort,n in [('primary',d.TEST),('shift',d.FIT)]:
                hist = np.load(DATA/f'{cohort}{s}.npz')['counts']
                self.assertEqual(hist.sum(),n)
                r = analyze.summary(hist,p)
                self.assertEqual(r,result[cohort]['by_worker'][j])
                actual = enumerate_calendars(*d.table(hist))
                self.assertAlmostEqual(actual/n,r['retrospective']['net'])
                if cohort=='primary':
                    log = -enumerate_calendars(*d.table(hist,d.STAKE,p['adaptive']))
                    self.assertAlmostEqual(log,result['test']['logs'][j])
        models = [json.loads((DATA/'plans.json').read_text())[str(s)] for s in d.SEEDS]
        samples = [np.load(DATA/f'primary{s}.npz')['counts'] for s in d.SEEDS]
        test = result['test']
        self.assertGreater(sum(analyze.certificate(samples,models,test['lower'])),np.log(20))
        self.assertLess(sum(analyze.certificate(samples,models,test['upper_bracket'])),np.log(20))
        self.assertEqual(recalibrate.analysis(),json.loads((d.ROOT/'retest.json').read_text()))

    def test_timed_counts(self):
        with open(d.ROOT/'timing.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),len(d.METHODS)*3*32)
        for row in rows:
            self.assertGreater(int(row['wall_ns']),0)
            self.assertGreaterEqual(int(row['calls']),int(row['n']))
            self.assertLessEqual(int(row['calls']),int(row['reads'])+2*int(row['n']))

    def test_digits(self):
        import digits
        data = np.load(DATA/'digit_weights.npz')
        test = np.load(DATA/'digit_test.npz')
        self.assertEqual(len(test['x']),597*512)
        w = [data[f'arr_{i}'] for i in range(4)]
        # First test image, regenerated independently of the stored histories.
        x,y = next(digits.records(w,[1200],72912,512))
        np.testing.assert_array_equal(x,test['x'][:512])
        np.testing.assert_array_equal(y,test['y'][:512])
        self.assertEqual(digits.analyze(),json.loads((d.ROOT/'digits.json').read_text()))

    def test_bayes_results(self):
        results = json.loads((d.ROOT/'posterior.json').read_text())
        data = np.load(DATA/'posterior.npz')
        for name,start,end in [('primary',1,2),('retest',3,4)]:
            rows = []
            for s in d.SEEDS:
                a = d.table(data[f'fit{s+start}'])
                plans = {m:d.solver.fit(*a,m)[1] for m in d.METHODS}
                rows.append(analyze.summary(data[f'test{s+end}'],plans))
            for m in rows[0]:
                self.assertAlmostEqual(np.mean([r[m]['net'] for r in rows]),results[name][m])
