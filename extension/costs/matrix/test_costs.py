"""Offline checks of the original run, with no timing assumptions."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import measure as m
import stop
import clock_control as cc


class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(m.HERE / 'samples.npz') as d:
            cls.rows = d['rows']
            cls.times = d['times']
            cls.matrices = d['matrices']
            cls.order = d['order']

    def test_frozen_design(self):
        manifest = json.loads((m.HERE / 'manifest.json').read_text())
        self.assertEqual(manifest['jobs'], list(map(list, m.JOBS)))
        self.assertEqual(manifest['n'], m.N)
        self.assertEqual(manifest['seed'], m.FIRST)
        for name, expected in manifest['sha256'].items():
            path = m.HERE / name
            self.assertEqual(expected, m.digest(path if path.exists() else m.SPENCER / name))
        np.testing.assert_array_equal(self.order, m.orders())
        self.assertEqual(self.rows.shape, (m.N, 20, 6))

    def test_all_scores_and_deadlines(self):
        for j, (plan, limit) in enumerate(m.JOBS):
            cpu, wall, calls, late, score, minus_count = self.rows[:, j].T
            self.assertTrue(np.all((calls >= 1) & (calls <= 9)))
            self.assertTrue(np.all((cpu > 0) & (wall > 0)))
            t = self.times[:, j]
            self.assertTrue(np.all((t > 0) == (np.arange(9) < calls[:, None])))
            self.assertTrue(np.all(np.diff(t, axis=1)[t[:, 1:] > 0] > 0))
            self.assertTrue(np.all(cpu >= t.max(1)))
            if limit:
                self.assertTrue(np.all((late == 0) | (late == 1)))
                np.testing.assert_array_equal((t > t[:, :1] + limit).sum(1), late)
                self.assertTrue(np.all((calls == 9) | (cpu - t[:, 0] >= limit)))
            else:
                self.assertTrue(np.all((late == 0) & (calls == 9)))
            m.checkbatch(self.matrices[:, j], self.rows[:, j, None, -2:])

    def test_native_search_prefix(self):
        # A late evaluation must never change the retained solution.
        for j, (plan, limit) in enumerate(m.JOBS):
            for i in (0, 71, 600, 1500, m.N - 1):
                n = self.rows[i, j, 2] - self.rows[i, j, 3] - 1
                a, trace = m.trial.search(m.FIRST + i, plan[:n])
                np.testing.assert_array_equal(a, self.matrices[i, j])
                np.testing.assert_array_equal(trace[-1], self.rows[i, j, -2:])

    def test_clock_boundary(self):
        seed = m.FIRST
        for finish, accepted in ((100, 1), (101, 0)):
            clock = iter([0, 1, finish, 102])
            meter = m.Meter(m.W, 100, lambda: next(clock))
            m.trial.evaluate = meter.score
            try:
                a, t = m.trial.search(seed, meter)
            finally:
                m.trial.evaluate = m.EVALUATE
            self.assertEqual(meter.late, 1 - accepted)
            b, u = m.trial.search(seed, m.W[:accepted])
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(t[-1], u[-1])

    def test_early_exit(self):
        manifest = json.loads((m.HERE / 'stop_manifest.json').read_text())
        self.assertEqual(manifest['jobs'], list(map(list, stop.JOBS)))
        for name, expected in manifest['sha256'].items():
            path = m.HERE / name
            self.assertEqual(expected, m.digest(path if path.exists() else m.SPENCER / name))
        with np.load(m.HERE / 'stop.npz') as data:
            np.testing.assert_array_equal(data['order'], stop.orders())
            matrices, rows, scores = data['matrices'], data['rows'], data['scores']
        for j in range(4):
            m.checkbatch(matrices[:, j], rows[:, j, None, -2:])
            self.assertTrue(np.all(rows[:, j, :2] > 0))
        for j in [0, 2]:
            full = scores[:, j]
            self.assertTrue(np.all(rows[:, j, 2] == 9))
            hit = np.where(full >= 4, np.arange(9) + 1, 9).min(1)
            np.testing.assert_array_equal(hit, rows[:, j+1, 2])
            early = np.where(np.arange(9) < hit[:, None], full, 0)
            np.testing.assert_array_equal(early, scores[:, j+1])
            np.testing.assert_array_equal(rows[:, j+1, 3], early.max(1))
            np.testing.assert_array_equal(rows[:, j, 3], full[:, -1])

    def test_clock_expectation(self):
        scores = np.array([[2, 4, 4, 4], [2, 2, 2, 4]])
        calls = np.array([1, 2])
        result = cc.compare(scores, calls)
        self.assertEqual(tuple(result[:4]), (1.5, 1, 2, .5))
        self.assertAlmostEqual(result[4], 2.5/np.sqrt(10))
        self.assertAlmostEqual(result[5], 2/np.sqrt(10))
        with np.load(m.HERE / 'stop.npz') as data:
            for j in (0, 2):
                scores, calls = data['scores'][:, j], data['rows'][:, j+1, 2]
                expected = cc.compare(scores, calls)
                best, a, b, p = cc.envelope(scores, calls)
                self.assertLessEqual((1-p)*a+p*b, calls.mean())
                self.assertGreaterEqual(best+1e-12, expected[4])
                # All empirical fixed lengths lie below the support line.
                means = scores.mean(axis=0)/np.sqrt(10)
                slope = (means[b-1]-means[a-1])/(b-a)
                self.assertGreaterEqual(slope, 0)
                self.assertTrue(np.all(means <= best + slope*(np.arange(1,10)-calls.mean()) + 1e-12))

    def test_summary(self):
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest)
            (path / 'samples.npz').symlink_to(m.HERE / 'samples.npz')
            (path / 'stop.npz').symlink_to(m.HERE / 'stop.npz')
            cc.summarize(path)
            self.assertEqual((path / 'clock.csv').read_bytes(),
                             (m.HERE / 'clock.csv').read_bytes())
            stop.summarize(path)
            self.assertEqual((path / 'stop.csv').read_bytes(),
                             (m.HERE / 'stop.csv').read_bytes())
            m.summarize(path)
            self.assertEqual((path / 'summary.csv').read_bytes(),
                             (m.HERE / 'summary.csv').read_bytes())


if __name__ == '__main__':
    unittest.main()
