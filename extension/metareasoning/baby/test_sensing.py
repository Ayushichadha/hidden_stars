import unittest
import numpy as np
import json
from sensing import ROOT, load, fit, deploy, shuffled, COSTS, UNIT, train


class TestSensing(unittest.TestCase):
    def test_late_information_skip(self):
        # At t=1 the bit is useless. At t=2 it reveals which action wins.
        z = np.array([[0,1,0],[0,1,1]])
        y = np.array([[0,0,1,0],[0,0,0,1]])
        for c in (0,10,4999,5000,5001):
            value,tree = fit(z,y,c)
            self.assertEqual(value,max(UNIT,2*UNIT-2*c))
            path,reads,masks,_ = deploy(tree,z)
            self.assertEqual(masks.tolist(),([2,2] if c<5000 else [0,0]))
            self.assertEqual(int(UNIT*y[np.arange(2),path].sum()-c*reads.sum()),value)

    def test_absorption_and_cost(self):
        z = np.array([[0,-1],[0,0],[0,1]])
        y = np.array([[1,1,1],[0,1,0],[0,0,1]])
        v,t = fit(z,y,1000)
        self.assertEqual(v,3*UNIT-2000)
        self.assertEqual(deploy(t,z)[1].tolist(),[0,1,1])

    def test_archives(self):
        sets = []
        for source in ('heldout.npz','inputs/fresh_fit.npz','inputs/fresh_test.npz'):
            with np.load(ROOT/source) as a:
                n,start = int(a['n']),int(a['start'])
                s = {start+100000*j+i for i in range(n) for j in range(4)}
                for old in sets:
                    self.assertFalse(s&old)
                sets.append(s)
                for t in range(5):
                    self.assertTrue(np.array_equal(a['a'][:,:,t,:8*t],a['a'][:,:,-1,:8*t]))
                    ended = a['x'][:,:,t,0]<0
                    self.assertTrue(np.all(a['y'][ended,t:]==a['y'][ended,-1,None]))

    def test_mask_respects_information(self):
        z,y,_ = load('heldout.npz')
        for group,models in zip(z,train()):
            for p in COSTS:
                path,n,m,_ = deploy(models[p],group)
                noisy = group.copy()
                for t in range(1,5):
                    s = (group[:,t]>=0)&((m&(1<<(t-1)))==0)
                    noisy[s,t] = (noisy[s,t]+1)%4
                check = deploy(models[p],noisy)
                for a,b in zip((path,n,m),check):
                    np.testing.assert_array_equal(a,b)

    def test_shuffle(self):
        z,_,_ = load('heldout.npz')
        for g in z:
            h = shuffled(g,np.random.default_rng(42))
            np.testing.assert_array_equal(h<0,g<0)
            for s in np.unique(g[:,0]):
                idx = g[:,0]==s
                np.testing.assert_array_equal(np.sort(h[idx],axis=0),np.sort(g[idx],axis=0))

    def test_training_curve(self):
        z,y,_ = load('inputs/fresh_fit.npz')
        for a,b in zip(z,y):
            reference = fit(a,b,0,'initial')[0]
            forced = fit(a,b,0,'always')[0]
            previous = np.inf
            for p in COSTS:
                value,m = fit(a,b,p)
                reads = deploy(m,a)[1].sum()
                self.assertGreaterEqual(value,reference)
                self.assertLessEqual(reads,previous)
                if p==0:
                    self.assertEqual(value,forced)
                previous = reads

if __name__=='__main__':
    unittest.main()
