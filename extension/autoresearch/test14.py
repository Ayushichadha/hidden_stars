"""Known values and independent objective checks for problems 14–26."""
import unittest
from itertools import product

import numpy as np
from scipy.integrate import quad

import probes14 as p


class ClassicalTests(unittest.TestCase):
    def test_determinism_and_hillclimb(self):
        for i in range(14, 27):
            row = p.run(i, 43014)
            self.assertEqual(row, p.run(i, 43014))
            direction = 1 if row['sense'] == 'max' else -1
            for key in ('a', 'b'):
                self.assertGreaterEqual(direction * (row[key] - row['start']), 0)

    def test_gaussian_equalities(self):
        g = np.array([1., 0, 0, 0])
        sharp = ((4/3)**.75 / 4**.25)**.5
        self.assertAlmostEqual(p._classical(14, g), sharp)
        self.assertAlmostEqual(p._classical(15, g), 3**(-.25))
        self.assertAlmostEqual(p._classical(16, g), 1/(np.pi**2))
        self.assertAlmostEqual(p._classical(17, np.r_[g, g]), sharp**2)

    def test_gaussian_sum_quadrature(self):
        c = np.array([.6, .1, .8, .4])
        k = np.array([1., 4., 7., 10.])
        def integral(f):
            return 2*quad(f, 0, np.inf, epsabs=1e-11, epsrel=1e-11)[0]
        def g(x):
            return c @ np.exp(-k*x*x)
        def d1(x):
            return c @ (-2*k*x*np.exp(-k*x*x))
        def d2(x):
            return c @ ((4*k*k*x*x-2*k)*np.exp(-k*x*x))
        n0, n1, n2 = [integral(lambda x: f(x)**2) for f in [g, d1, d2]]
        self.assertAlmostEqual(p._classical(15, c), n1**.5/(n0*n2)**.25)
        n4 = integral(lambda x: g(x)**4)
        self.assertAlmostEqual(p._classical(16, c), n4**4/(n0**6*n1**2))
        # Compute Fourier norm by numerical integration of a 64-term expansion.
        terms = np.array(list(product(range(4), repeat=3)))
        weights = np.prod(c[terms], axis=1)
        scales = np.sum(k[terms], axis=1)
        fourier4 = integral(lambda t: (weights @ (np.sqrt(np.pi/scales)
                            * np.exp(-(np.pi*t)**2/scales)))**4)
        self.assertAlmostEqual(p._classical(14, c), fourier4**.25/n4**.75)

    def test_maximal_known_configurations(self):
        for n in [1, 2, 8, 32]:
            self.assertAlmostEqual(p._maximal(3*np.arange(n), np.ones(n)), 1.5-.5/n)

    def test_oval_variation(self):
        self.assertAlmostEqual(p._oval(np.zeros(4)), 1.)
        c = np.array([.5, -.14, .02, .2])
        self.assertLessEqual(p._oval(c, 24), p._oval(c, 12)+1e-12)

    def test_known_polynomial(self):
        # z^15 - 15z has critical points at the fourteenth roots of unity.
        w = np.exp(2j*np.pi*np.arange(14)/14)
        z = np.r_[0., 15**(1/14)*w]
        x = np.r_[z.real, z.imag]
        self.assertAlmostEqual(p._polynomial(20, x), 15**(-1/14))
        self.assertAlmostEqual(p._polynomial(22, x), 15/14 / 15**(1/14))
        # Full grid lower bound at the same sites, using closed-form values.
        q = p.SMALE[:, None]
        vals = abs((q**15 - 15*q + 14*w) / ((q-w)*15*(q**14-1)))
        self.assertAlmostEqual(p._polynomial(23, x), vals.min(axis=1).max())
        expected = .5 * (14/(14*15**(4/14))) * (14/(14**2*15**(4/14)))
        self.assertAlmostEqual(p._polynomial(24, x), expected)
        z = z / 15**(1/14)
        candidates = [(2*a+b)/3 for a in z for b in z if a!=b]
        expected = max(min(abs(t-w/15**(1/14))) for t in candidates)
        self.assertAlmostEqual(p._polynomial(21, x), expected)

    def test_disk_and_graphon(self):
        self.assertAlmostEqual(p._crouzeix([1., 1., 0., 0., 1.]), 2.)
        w = np.array([[.16,.35],[.35,.88]])
        total = 0.
        for labels in product(range(2), repeat=10):
            total += np.prod([w[labels[i],labels[j+5]]
                              for i in range(5) for j in range(5)
                              if (i-j)%5 not in (0, 1)])
        self.assertAlmostEqual(p._density(w), total/1024, places=12)
        self.assertAlmostEqual(p._density(np.full((2,2),.5)), 2**-15)


if __name__ == '__main__':
    unittest.main()
