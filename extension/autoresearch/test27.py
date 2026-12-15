"""Checks for the paired probes on IDs 27 through 40."""
import unittest
from itertools import product
from math import log, sqrt

import numpy as np

import probes27 as p


class Tests(unittest.TestCase):
    def test_replay(self):
        for i in range(27, 41):
            with self.subTest(i=i):
                d = p.run(i, 222)
                self.assertEqual(d, p.run(i, 222))
                self.assertEqual(d["scope"], "direct")
                compare = self.assertGreaterEqual if d["sense"] == "max" else self.assertLessEqual
                for key in ["a", "b"]:
                    compare(d[key], d["start"])

    def test_floor_bound(self):
        c = np.zeros(11, dtype=int)
        c[0] = -1
        self.assertAlmostEqual(p._chebyshev_bound(c), log(2))
        self.assertIsNone(p._chebyshev_bound(-c))

    def test_peak(self):
        self.assertAlmostEqual(p._peak(np.ones(16, dtype=int)), 4)
        self.assertAlmostEqual(p._peak(np.array([1, 1, -1])), sqrt(5/3))

    def test_entropy(self):
        self.assertAlmostEqual(p._entropy_ratio(np.array([2, 1, 1, 0, 0])),
                               log(5) / -(0.8*log(0.4) + 0.2*log(0.2)))

    def test_design(self):
        self.assertEqual(p._design_value(np.eye(3, dtype=int)*7), 6)
        self.assertIsNone(p._design_value(np.eye(3, dtype=int)[:2]*7))

    def test_cubes(self):
        grid = np.array(list(product((0.,1.), repeat=3)))
        self.assertAlmostEqual(p._cube_side(grid), 2.)

    def test_game(self):
        pmf = np.array([5, 25, 20, 14])
        hits = sum(pmf[a]*pmf[b]*pmf[c]*pmf[d] for a,b,c,d in product(range(4), repeat=4)
                   if a+b+c < 2*d)
        self.assertEqual(p._beat_average(pmf), hits/64**4)

    def test_discrepancy(self):
        for signs in product((-1, 1), repeat=7):
            for m in range(1, 8):
                if any(abs(sum(signs[d-1:m:d])) > 2 for d in range(1, m+1)):
                    break
            else:
                m = 8
            self.assertEqual(p._prefix(np.array(signs)), m-1)


if __name__ == "__main__":
    unittest.main()
