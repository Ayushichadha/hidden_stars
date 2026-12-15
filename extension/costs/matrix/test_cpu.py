"""Offline replay for the measured CPU envelope."""
import json
from pathlib import Path
import tempfile
import unittest

import measure as m
import numpy as np
import cpu_collect as c
import cpu_envelope as e


class CpuEnvelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(m.HERE / 'cpu.npz') as data:
            cls.rows = data['rows']
            cls.order = data['order']
            cls.matrices = data['matrices']
            cls.scores = data['scores']

    def test_stamp(self):
        manifest = json.loads((m.HERE / 'cpu_manifest.json').read_text())
        self.assertEqual(manifest['jobs'], list(map(list, c.JOBS)))
        self.assertEqual(manifest['seed'], c.FIRST)
        self.assertEqual(self.rows.shape, (2048, 20, 5))
        self.assertTrue(np.all(self.rows[:, :, :2] > 0))
        np.testing.assert_array_equal(self.order, c.orders())
        for name, expected in manifest['sha256'].items():
            path = m.HERE / name
            self.assertEqual(expected, m.digest(path if path.exists() else m.SPENCER / name))

    def test_all_prefixes(self):
        for j, (p, count) in enumerate(c.JOBS):
            m.checkbatch(self.matrices[:, j], self.rows[:, j, None, -2:])
            full = self.scores[:, c.JOBS.index((p, 9))]
            fixed = self.rows[:, j, 2]
            if count:
                self.assertTrue(np.all(fixed == count))
            else:
                np.testing.assert_array_equal(fixed, np.where(full >= 4, np.arange(9)+1, 9).min(1))
                ids = np.array([c.JOBS.index((p, i)) for i in fixed])
                np.testing.assert_array_equal(self.matrices[:, j], self.matrices[np.arange(c.N), ids])
            np.testing.assert_array_equal(self.scores[:, j],
                                          np.where(np.arange(9) < fixed[:, None], full, 0))
            np.testing.assert_array_equal(self.rows[:, j, 3], self.scores[:, j].max(1))

    def test_linprog_support(self):
        # A supporting line certifies optimality against all fixed choices.
        cost = self.rows[:, :, 0].mean(axis=0)
        value = self.rows[:, :, 3].mean(axis=0)
        for target in (18, 19):
            for choices in (c.JOBS[target][0], 'WT'):
                ids = [i for i, (p, n) in enumerate(c.JOBS) if n and p in choices]
                x, y = cost[ids], value[ids]
                z, a, b, p = (v[0] for v in e.best(x[None, :], y[None, :], cost[[target]]))
                self.assertLessEqual((1-p)*x[a] + p*x[b], cost[target] + 1e-8)
                self.assertAlmostEqual(z, (1-p)*y[a] + p*y[b])
                slope = 0 if a == b else (y[b] - y[a])/(x[b]-x[a])
                self.assertGreaterEqual(slope, 0)
                self.assertTrue(np.all(y <= z + slope*(x-cost[target]) + 1e-12))

    def test_degenerate_controls(self):
        cost = np.array([[2., 2., 4.]])
        score = np.array([[1., 3., 2.]])
        with self.assertRaises(ValueError):
            e.best(cost, score, np.array([1.]))
        self.assertEqual(e.best(cost, score, np.array([3.]))[0][0], 3.)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest)
            (path / 'cpu.npz').symlink_to(m.HERE / 'cpu.npz')
            e.summarize(path)
            for name in ('cpu_endpoints.csv', 'cpu_envelope.csv'):
                self.assertEqual((path / name).read_bytes(), (m.HERE / name).read_bytes())


if __name__ == '__main__':
    unittest.main()
