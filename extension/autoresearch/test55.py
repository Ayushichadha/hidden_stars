"""Independent local checks for the workers in probes55."""
import json
import math
import random
import unittest
from itertools import product

import numpy as np

import probes55 as p


class TestLateProblems(unittest.TestCase):
    def test_contract(self):
        for i in range(55, 68):
            with self.subTest(problem=i):
                first = p.run(i, 175)
                self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), p.run(i, 175))
                self.assertEqual(first['sense'], 'min' if i == 65 else 'max')
                self.assertEqual(first['scope'], 'proxy' if i == 66 else 'direct')
                for k in ('a', 'b'):
                    if first['sense'] == 'min':
                        self.assertLessEqual(first[k], first['start'])
                    else:
                        self.assertGreaterEqual(first[k], first['start'])

    def test_opposite_directions(self):
        main = p.run(57, 12)
        alt = main["alternative"]
        self.assertEqual((main["sense"], alt["sense"]), ("max", "min"))
        self.assertEqual(main["start"], alt["start"])
        for key in ("a", "b"):
            self.assertLessEqual(alt[key], main["start"])
            self.assertGreaterEqual(main[key], main["start"])

    def test_pentagon_free(self):
        self.assertEqual(p._pentagon_free([(i, i*i) for i in range(9)]), 4)
        self.assertEqual(p._pentagon_free([(0, 0), (0, 4), (4, 4), (4, 0), (1, 2)]), 5)

    def test_capacity_constraints(self):
        for i, (low, high) in {
            55: (0, math.sqrt(10)), 56: (64, 32*8), 57: (1, 21**.25),
            58: (4, 8), 59: (1, 64*64), 60: (4, 16), 61: (0, 1.5),
            62: (0, math.pi), 63: (0, 1), 64: (0, 1),
            65: (11, 110), 66: (-6, 999), 67: (70, 110)
        }.items():
            with self.subTest(problem=i):
                result = p.run(i, 37856)
                for k in ('start', 'a', 'b'):
                    self.assertLessEqual(low, result[k])
                    self.assertLessEqual(result[k], high)

    def test_independent_harmonic(self):
        # Legendre polynomial P_10 is a zonal harmonic. Compute its fourth
        # moment by polynomial multiplication over rationals via integer
        # coefficients, avoiding point evaluations or quadrature.
        from fractions import Fraction
        poly = np.array([-63, 3465, -30030, 90090, -109395, 46189], dtype=object)
        fourth = np.convolve(np.convolve(poly, poly), np.convolve(poly, poly))
        value = sum(Fraction(a, 2*k+1) for k, a in enumerate(fourth))*21**2/256**4
        basis, weights = p._basis()
        self.assertAlmostEqual(weights @ (basis[:, 0]**4), float(value), places=9)

    def test_hull(self):
        perimeter = [(0, 0), (1, 4), (5, 3), (6, 0), (3, -2)]
        self.assertEqual(set(p._hull(perimeter)), set(perimeter))
        self.assertEqual(set(p._hull(perimeter + [(3, 1)])), set(perimeter))

    def test_integer_lift(self):
        r = random.Random(10555)
        cube = list(product(range(4), repeat=3))
        for _ in range(200):
            x = [p._lift(q) for q in r.sample(cube, 5)]
            det = round(np.linalg.det([(*q, 1) for q in x]))
            self.assertEqual(p._legal(x[:4], x[4]), det != 0)
        for sample in [list(product(range(2), repeat=3))[:5],
                       [(0, 0, 1), (1, 2, 1), (3, 0, 1), (1, 3, 1), (0, 1, 1)]]:
            x = [p._lift(q) for q in sample]
            self.assertFalse(p._legal(x[:4], x[4]))

    def test_rectangular_path(self):
        # Supplement the continuous support proof with face and corner
        # checks on a grid of angles, including long narrow rectangles.
        for w in np.arange(1, 101)/100:
            length = math.floor(200*(math.sqrt(2)-w))/100
            t = np.linspace(0, math.pi/2, 1001)
            s, c = np.sin(t), np.cos(t)
            for a, b in product((-1, 1), repeat=2):
                x = (length*c*(1+a) + w*s*(1+b))/2
                y = (length*s*(1-a) + w*c*(1+b))/2
                self.assertTrue(np.all(np.minimum(x, y) <= 1+1e-12))
                self.assertTrue(np.all(x >= 0) and np.all(y >= 0))


if __name__ == '__main__':
    unittest.main()
