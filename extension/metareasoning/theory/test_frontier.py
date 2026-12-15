import unittest
from fractions import Fraction as F
from itertools import product
import numpy as np
from frontier import envelope, add, frontier

class FrontierTests(unittest.TestCase):
    def test_exact_sums(self):
        rng=np.random.default_rng(916)
        for _ in range(50):
            lines=[[(int(q),int(v)) for q,v in rng.integers(0,10,(4,2))] for _ in range(3)]
            allchoices=[(sum(q),sum(v)) for q,v in (zip(*p) for p in product(*lines))]
            out=add(list(map(envelope,lines)))
            self.assertEqual(out,envelope(allchoices))
            for c in (F(0),F(1,3),F(1),F(5)):
                self.assertEqual(max(r-q*c for q,r in allchoices),max(r-q*c for _,q,r in out))

    def test_synergy(self):
        # Two independent fair bits determine the final choice by parity.
        # Either bit alone leaves that choice equiprobable.
        z=np.array([[0,a,b] for a,b in product(range(2),repeat=2)])
        y=np.array([[0,0,a^b,1-(a^b)] for _,a,b in z])
        self.assertEqual(frontier(z,y), [(F(0),8,4),(F(1,4),0,2)])

    def test_clock_and_query(self):
        # With a single later observation enumerate all feasible strategies.
        rng=np.random.default_rng(294)
        z=np.array([[a,b] for a,b in product(range(2),repeat=2)])
        for _ in range(80):
            y=rng.integers(-2,4,size=(4,3))
            opts=[]
            for i in (0,2):
                opts.append([(0,y[i,k]+y[i+1,k]) for k in range(3)]+
                            [(2,y[i,j]+y[i+1,k]) for j,k in product((1,2),repeat=2)])
            lines=[(q+s,r+t) for (q,r),(s,t) in product(*opts)]
            self.assertEqual(frontier(z,y),envelope([(int(q),int(r)) for q,r in lines]))

    def test_termination(self):
        z=[[0,-1],[0,1],[0,0]]
        y=[[1,1,1],[0,1,0],[0,0,1]]
        self.assertEqual(frontier(z,y),[(F(0),2,3),(F(1,2),0,2)])
        y[0][1]=0
        with self.assertRaises(ValueError):frontier(z,y)

if __name__=='__main__':
    unittest.main()
