"""Unit and released-output consistency tests. Run in this directory."""
import csv
from fractions import Fraction
import itertools
import json
from pathlib import Path
import unittest

import numpy as np

from experiment import ACTIONS, check, choose, decompose, predict, selected


class AstraTests(unittest.TestCase):
    def test_check(self):
        self.assertEqual(check('autoconvolution64', [1]*64), -2)
        with self.assertRaises(ValueError):
            check('autoconvolution64', [-1]+[1]*63)
        with self.assertRaises(ValueError):
            check('packing26', [0.5, 0.5, 0.2]*26)
        self.assertEqual(check('packing26', [0.5, 0.5, Fraction(0)]*26), 0)

    def test_matching_enumeration(self):
        y = np.array([[[0, 2, 6], [3, 1, 5], [2, 7, 8]]], dtype=float)
        a = np.array([[1, 0, 1]])
        b = np.array([[2, 2, 2]])
        mix, match = decompose(y, a, b)
        rand = np.mean([selected(y, a[:, idx]).mean()
                        for idx in itertools.permutations(range(3))])
        self.assertAlmostEqual(mix.item(), rand - selected(y, b).mean())
        self.assertAlmostEqual(match.item(), selected(y, a).mean() - rand)

    def test_constant_features_and_ties(self):
        x = np.ones((8, 3))
        y = np.arange(24).reshape(8, 3)
        b, d = predict(x, y, x[:2])
        np.testing.assert_array_equal(d, np.zeros_like(d))
        np.testing.assert_array_equal(b[0], y.mean(axis=0))
        cv = choose([(np.arange(8), x, y)])
        self.assertEqual(cv['by_utility'], 0.)
        self.assertEqual(cv['by_mse'], 0.)

    def test_released_outputs(self):
        path = Path(__file__).parent
        stats = json.loads((path/'results.json').read_text())['paired_test']
        with (path/'decisions.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 72)
        self.assertEqual(len(set(r['seed'] for r in rows)), 72)
        y = np.array([[float(r[a]) for a in ACTIONS] for r in rows])
        self.assertTrue(np.allclose(y.sum(axis=1), 0., atol=1e-14))
        for method, v in stats.items():
            gains = [float(r[r[method]]) - float(r[r['time']]) for r in rows]
            self.assertAlmostEqual(np.mean(gains), v['gain'])
            self.assertAlmostEqual(v['gain'], v['action_mix'] + v['matching'])
            self.assertLessEqual(v['gain'], stats['state_hindsight']['gain'])
        # Independent archive summary regression check.
        self.assertEqual(stats['ridge']['changes'], 25)
        self.assertAlmostEqual(stats['ridge']['gain'], -0.00011281391248144707, places=13)
        np.testing.assert_allclose(stats['ridge']['ci95'],
                                   [-0.0002510363293702304, 1.5817233388654998e-05])


if __name__ == '__main__':
    unittest.main()
