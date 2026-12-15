"""Smoke, algebraic and negative checks on the ID 41–54 pilot."""
import itertools as it
import math
import unittest

import numpy as np

import probes41 as m


class Tests41(unittest.TestCase):
    def test_trials(self):
        for i in range(41,55):
            with self.subTest(task=i):
                y = m.run(i, 2107)
                self.assertEqual(y, m.run(i, 2107))
                for row in [y] + ([y["alternative"], y["notebook"]] if i == 52 else []):
                    for t in ['a', 'b']:
                        self.assertTrue(math.isfinite(row[t]))
                        sign = 1 if row["sense"] == "max" else -1
                        self.assertGreaterEqual(sign*row[t], sign*row['start'])
                    self.assertIn(row['scope'], ['direct', 'proxy'])

    def test_tetrahedron(self):
        tet = m._unit(np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]))
        self.assertAlmostEqual(m._polytope(tet), 8/(9*math.sqrt(3)))
        with self.assertRaises(AssertionError):
            m._polytope(2*tet)

    def test_sum_sets(self):
        z = list(range(7))
        for i in range(42,45):
            self.assertEqual(m._sum_metric(i,z), 1)
        self.assertAlmostEqual(m._sum_metric(44,[0,1,3]), 1 + math.log(7/6)/math.log(7))
        self.assertEqual(m._sum_metric(45,list(range(10))), 37)

    def test_simple_graphs(self):
        k4 = set(it.combinations(range(4),2))
        self.assertEqual(m._cycle_count(4,k4), 3)
        with self.assertRaises(AssertionError):
            m._cycle_count(4,k4 - {(0,1)})
        # K12 plus the four spokes 12--{0,1,2,3}.
        edges = set(it.combinations(range(12),2)) | {(j,12) for j in range(4)}
        self.assertEqual(m._triangles(edges), 6*(220+6)/15**3)

    def test_amgm(self):
        self.assertAlmostEqual(m._matrix_score(np.stack([np.eye(3)]*4)), 1)
        z = np.arange(1,5)
        self.assertAlmostEqual(m._matrix_score(np.sqrt(z[:,None,None])*np.eye(3)),
                               np.mean(z)**4/math.prod(z))

    def test_planar(self):
        r = np.random.default_rng(7101)
        t = r.random((11,2))/2
        a = min(abs(np.linalg.det([x-y,z-y])) for x,y,z in it.combinations(t,3))
        self.assertAlmostEqual(m._planar(48, t), a)
        p = r.random((13,2))/2
        self.assertAlmostEqual(m._planar(49,p),m._planar(49,p*np.array([1.7,1.1])+.1))
        q = np.array(list(it.product(range(4), repeat=2)))/3
        self.assertAlmostEqual(m._planar(50, q), math.sqrt(18))

    def test_predicates(self):
        for u in range(120):
            self.assertEqual(m._squarefree((u+1)**2+1), u+1 in m._clique_options(True)[0])
        self.assertTrue(m._squarefree(123))
        self.assertFalse(m._squarefree(50))

    def test_residuals(self):
        x = np.column_stack([np.arange(10)*math.pi/5, np.ones(10)])
        self.assertGreater(m._polygon(x),0)
        tv = np.random.default_rng(412).normal(size=(7,2,3))
        self.assertIsNotNone(m._cylinder_loss(tv))
        z = tv.copy()
        z[:,0] += z[:,1]
        self.assertAlmostEqual(m._cylinder_loss(z),m._cylinder_loss(tv))
        z[2,1]=z[3,1]
        self.assertIsNone(m._cylinder_loss(z))


if __name__ == "__main__":
    unittest.main()
