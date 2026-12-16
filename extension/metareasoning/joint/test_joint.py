import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

import analyze as a
import collect


class JointStudy(unittest.TestCase):
    def test_one_read(self):
        rng = np.random.default_rng(14)
        for _ in range(10):
            x = rng.integers(2, size=(15, 5))
            y = rng.integers(31, 42, size=(15, 6))
            z = np.zeros(15, int)
            t, q = a.assign(a.plans(z, x, y), z, x, True)
            actual = (40*y[np.arange(15), t]-q).sum()
            value = 40*y.sum(0).max()
            for j in range(1, 5):
                for lo, hi in itertools.product(range(j, 6), repeat=2):
                    v = y[np.arange(15), np.where(x[:, j], hi, lo)].sum()
                    value = max(value, 40*v-15)
            self.assertEqual(actual, value)

    def test_maximum(self):
        rng = np.random.default_rng(15)
        e = rng.normal(size=(15, 7))
        m = rng.normal(size=(7, 6))
        groups = np.array_split(np.arange(7), 3)
        all_maps = [sum(e[:, g] @ m[g, t] for g, t in zip(groups, ts))
                    for ts in itertools.product(range(6), repeat=3)]
        np.testing.assert_allclose(a.maximum(e, m, groups), np.max(all_maps, axis=0))

    def test_records(self):
        data = np.load(a.ROOT/'data/cohort.npz')
        np.testing.assert_array_equal(data['seeds'], collect.FIRST+np.arange(collect.N))
        self.assertTrue(np.all(np.diff(data['x'].astype(int)) >= 0))
        np.testing.assert_array_equal(data['z'] >= 37, data['x'][:, 0])
        self.assertTrue((data['y'] >= data['z'][:, None]).all())
        tab = collect.run_math.tables('cap5')
        for i in (0, 511, 512, 16202, 32678, 65535):
            row = collect.row(collect.FIRST+i, tab)
            np.testing.assert_array_equal(row, np.r_[data['z'][i], data['x'][i], data['y'][i], data['digest'][i]])

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            a.main(path)
            for name in ['results.json', 'strata.csv']:
                self.assertEqual((path/name).read_bytes(), (a.ROOT/'data'/name).read_bytes())
