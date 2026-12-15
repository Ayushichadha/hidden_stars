"""Independent special cases for the finite mathematical probes."""
import unittest
from math import pi, sqrt, exp, cos
import numpy as np
from scipy.integrate import quad
from scipy.special import eval_hermite
import probes01 as p


class TestFirstProblems(unittest.TestCase):
    def test_paired(self):
        for i in range(1,14):
            r = p.run(i,931)
            self.assertEqual(r,p.run(i,931))
            for k in ('a','b'):
                self.assertTrue(np.isfinite(r[k]))
                self.assertGreaterEqual((r[k]-r['start'])*(1 if r['sense']=='max' else -1),0)

    def test_uniform_steps(self):
        for i,answer in zip(range(2,7),[2.,2/3,2.,.5,.25]):
            self.assertAlmostEqual(p._step_score(i,np.full(32,10)),answer)
        with self.assertRaises(AssertionError):
            p._step_score(2,np.array([3,-1]))
        self.assertAlmostEqual(p._step_score(4,np.array([3,-1])),9.)
        self.assertAlmostEqual(p._step_score(5,np.array([20,0])),1.)

    def test_sections(self):
        # At common origin the triangle union has two linear sections
        # meeting at z=1/2. The square tube union has side (1+2z)/3.
        self.assertAlmostEqual(p._triangles(np.zeros(8)),9/32)
        self.assertAlmostEqual(p._prisms(np.zeros((9,2))),13/27)
        self.assertAlmostEqual(p._triangles(np.arange(8)*8),.5)
        self.assertAlmostEqual(p._prisms(np.arange(18).reshape(9,2)*12),1.)

    def test_gaussian(self):
        eps,b=1.,.001
        def f(x):
            y=x*sqrt(2*pi)
            return exp(-pi*x*x)*(eval_hermite(4,y)-12-eps+b*(eval_hermite(8,y)-1680))
        self.assertAlmostEqual(f(sqrt(p._hermite([eps,b]))),0.)
        for u in [0.,.25,.7]:
            self.assertAlmostEqual(quad(lambda x:f(x)*cos(2*pi*x*u),-8,8)[0],f(u))
        a,b=.2,.04
        mass=quad(lambda t:t**3*(1-a*t)*(1-b*t)**2*exp(-t),0,np.inf)[0]/6
        self.assertAlmostEqual(p._lp([a,b]),1/(24*(4*a)**4*mass))

    def test_density(self):
        self.assertAlmostEqual(p._density(np.array([8,8,8,0,0,0])),pi/6)
        self.assertAlmostEqual(p._density(np.array([8,8,8,4,4,4])),pi/6)
