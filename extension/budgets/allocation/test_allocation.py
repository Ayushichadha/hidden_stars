"""Verify the experimental ledger without any new agent calls or downloads."""
import csv
import hashlib
import unittest

import numpy as np

import analyze
import variance
import factorial
import collect as c


class Collection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes, cls.cases = analyze.data(c.HERE)

    def test_inputs(self):
        for file in ('protocol.sha256', 'sealed.sha256', 'scores.sha256', 'diagnostic.sha256'):
            for line in (c.HERE/file).read_text().splitlines():
                h, name = line.split()
                self.assertEqual(hashlib.sha256((c.HERE/name).read_bytes()).hexdigest(), h)
        self.assertEqual(len(self.episodes), 384)
        self.assertEqual(len(set(b for _, _, b in c.design())), 384)
        self.assertTrue(np.all(self.cases[:, :, 1:] >= self.cases[:, :, :1]))

    def test_paths(self):
        for i in c.loop.TASKS:
            for age in (0, 240):
                seed = 887000000
                case = c.start(i, seed, age)
                scores = c.full(i, case)
                original = c.loop.generate(i, seed, warm=bool(age))[2]
                self.assertEqual(case[1], original[1])
                np.testing.assert_array_equal(scores, original[16:])
                np.testing.assert_array_equal(scores, [c.path(i, case, p) for p in range(16)])

    def test_fresh_determinism(self):
        # Recompute a development call and a full held-out row per task and age.
        for j in range(0, len(self.episodes), c.REPS):
            ep = self.episodes[j]
            p, off, v = ep['logs'][0]['trials'][-1]
            case = c.start(ep['task'], ep['base']+off, ep['age'])
            self.assertAlmostEqual(v, c.path(ep['task'], case, p), places=10)
            validation = c.start(ep['task'], ep['base']+1024, ep['age'])
            np.testing.assert_allclose(self.cases[j, 0], np.r_[validation[1], c.full(ep['task'], validation)],
                                       atol=1e-10, rtol=1e-10)

    def test_decisions_and_budgets(self):
        archive = {i: c.fit(i) for i in c.loop.TASKS}
        for ep, (i, age, base) in zip(self.episodes, c.design(), strict=True):
            self.assertEqual((ep['task'], ep['age'], ep['base']), (i, age, base))
            roots = {int(k): v for k, v in ep['roots'].items()}
            self.assertLess(max(roots), 1024)
            vals = {}
            self.assertEqual(len(ep['logs']), 12)
            self.assertEqual({(d['arm'], d['policy']) for d in ep['logs']},
                             {(a, p) for a in c.ARMS for p in c.POLICIES})
            for job in ep['logs']:
                trials = job['trials']
                self.assertEqual(len(trials), c.TRIALS)
                self.assertGreater(job['total_ns'], job['path_ns'])
                used = set()

                def ask(p, count):
                    plan, off, value = trials[len(used)]
                    self.assertEqual(plan, p)
                    self.assertEqual(off, count + (32*p if job['arm'] == 'independent' else 0))
                    self.assertGreaterEqual(value, roots[off])
                    self.assertNotIn((off, p), used)
                    used.add((off, p))
                    self.assertEqual(vals.setdefault((off, p), value), value)
                    return value-roots[off]

                plan, mean = c.controller(job['policy'], ask)
                self.assertEqual(len(used), c.TRIALS)
                self.assertEqual(plan, job['chosen'])
                self.assertAlmostEqual(mean, job['mean'])
                if job['arm'] == 'independent':
                    self.assertEqual(len({k for k, _ in used}), c.TRIALS)
                if job['policy'] == 'race':
                    self.assertEqual(sorted(sum(pp == p for _, pp in used) for p in c.ANCHORS),
                                     [2, 2, 2, 2, 4, 4, 8, 8])
            mu, means = archive[i]
            self.assertEqual(ep['refs']['archive'], means.mean(0).argmax())
            self.assertEqual(ep['refs']['first'], means[np.argmin(abs(mu-roots[0]))].argmax())

    def test_diagnostic(self):
        rows = variance.variance_table(self.episodes, self.cases)
        with (c.HERE/'variance.csv').open() as f:
            old = list(csv.DictReader(f))
        for row, past in zip(rows, old, strict=True):
            self.assertAlmostEqual(row['ratio'], float(past['ratio']))
        # Sum of all pairwise squared differences equals n times centered sum.
        y = self.cases[:, :, np.array(c.ANCHORS)+1] - self.cases[:, :, :1]
        z = y - y.mean(axis=1, keepdims=True)
        within = z.var(axis=2, ddof=0).sum(axis=1)*len(c.ANCHORS)**2
        total = (z*z).sum((1, 2))*(len(c.ANCHORS)-1)
        for i in c.loop.TASKS:
            ix = np.array([ep['task'] == i for ep in self.episodes])
            row = next(r for r in rows if r['task'] == i and r['age'] == 'all')
            self.assertAlmostEqual(row['ratio'], within[ix].sum()/total[ix].sum())

    def test_tables(self):
        info, arrays = analyze.extract(self.episodes, self.cases)
        summary, tasks = analyze.aggregate(info, arrays)
        comparisons = analyze.bootstrap(info, arrays)
        contrasts = factorial.factorial(info, arrays)
        self.assertAlmostEqual(contrasts[0]['gap'], (comparisons[0]['gap']+comparisons[2]['gap'])/2)
        self.assertAlmostEqual(contrasts[2]['gap'], comparisons[0]['gap']-comparisons[2]['gap'])
        self.assertEqual(sum(r['primary'] for r in comparisons), 2)
        for table, rows in [('summary', summary), ('tasks', tasks), ('contrasts', comparisons),
                            ('factorial', contrasts)]:
            with (c.HERE/(table+'.csv')).open() as f:
                saved = list(csv.DictReader(f))
            for r, previous in zip(rows, saved, strict=True):
                for key, actual in r.items():
                    if isinstance(actual, str):
                        self.assertEqual(actual, previous[key])
                    else:
                        self.assertAlmostEqual(actual, float(previous[key]), places=10)
        self.assertTrue((arrays['test'] <= arrays['test'][:, -1, None]).all())


if __name__ == '__main__':
    unittest.main()
