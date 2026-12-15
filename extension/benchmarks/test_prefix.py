import itertools
import unittest
import numpy as np
from prefix import audit, train_prefix, apply
from bounds import upper


class TestPrefix(unittest.TestCase):
    def test_exhaustive(self):
        z=np.array([[0,0],[0,1],[1,0],[1,1],[1,1]])
        paths=[(0,),(1,),(0,0),(0,1),(1,0),(1,1)]
        policies=[(2,dict(zip(paths,v)),0) for v in itertools.product((False,True),repeat=6)]
        rng=np.random.default_rng(12)
        for _ in range(12):
            y=rng.integers(2,size=(5,3))
            oracle=max(y[np.arange(5),apply(m,z)].sum() for m in policies)
            self.assertEqual(audit(z,y)['prefix'],oracle)

    def test_unobserved_fallback_and_ties(self):
        z=np.array([[0,1],[0,2]])
        y=np.array([[0,1,0],[0,0,1]])
        self.assertEqual(train_prefix(z,y)[0],1)
        a=apply(train_prefix(z,y),np.array([[0,3],[1,4]]))
        self.assertEqual(a.tolist(),[1,1])
        m=train_prefix(z,y,99)
        self.assertEqual(apply(m,z).tolist(),[1,1])
        self.assertEqual(apply(train_prefix(z,np.zeros_like(y)),z).tolist(),[2,2])

    def test_absorbing(self):
        z=np.array([[0,-1],[1,2]])
        audit(z,np.array([[0,1,1],[1,0,1]]))
        with self.assertRaises(AssertionError):
            audit(z,np.array([[0,1,0],[1,0,1]]))

    def test_gap(self):
        y=np.array([[1,0,0],[0,0,1]])
        z=np.array([[0,1],[0,2]])
        result=audit(z,y)
        self.assertEqual(result['prefix'],1)
        self.assertEqual(result['oracle'],2)
        self.assertGreater(upper(0,.2,100)['radius'],upper(0,.2,1000)['radius'])
