"""Independent checks for the two finite geometry samples. Run from geometry/."""
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import analyze
import replicate


def independent_check(task, data):
    """Reconstruct all native objectives using vectorized integer arrays."""
    n = (16,14,11)[task]
    assert data.shape[1:] == (6, 22+3*n) and np.issubdtype(data.dtype, np.integer)
    for rows in np.array_split(data, 16):
        p = rows[:,:,22:].astype(np.int64).reshape(-1,n,3)
        assert np.all((0<=p)&(p<=10000))
        if task != 1:
            assert (p[:,:,2]==0).all()
        if task == 2:
            assert np.all(p.sum(-1)<=10000)
            i,j,k = np.array(list(itertools.combinations(range(n),3))).T
            a,b = p[:,j]-p[:,i],p[:,k]-p[:,i]
            det = a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
            lo = np.abs(det).min(1)
            hi = np.full(len(p),100000000)
        else:
            gram = p@p.swapaxes(1,2)
            norms = gram.diagonal(axis1=1,axis2=2)
            all_sq = norms[:,:,None]+norms[:,None,:]-2*gram
            i,j = np.triu_indices(n,k=1)
            sq = all_sq[:,i,j]
            lo,hi = sq.min(1),sq.max(1)
        np.testing.assert_array_equal(rows[:,:,20:22].reshape(-1,2),np.stack([lo,hi],axis=1))
        assert (lo>0).all() and (lo<=hi).all()


class GeometryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {}
        for label in ('','fresh_'):
            with np.load(label+'constructions.npz') as a:
                cls.data[label] = [a[str(t)] for t in range(3)]

    def test_every_configuration(self):
        for records in self.data.values():
            for t, raw in enumerate(records):
                independent_check(t,raw)

    def test_causal_paths_and_progress(self):
        for records in self.data.values():
            for raw in records:
                hist = raw[:,:,:20].reshape(len(raw),6,5,4).astype(np.int64)
                for k in range(5):
                    np.testing.assert_array_equal(hist[:,k,:k+1],hist[:,5,:k+1])
                previous = hist[:,:,:,:2]
                next_ = np.concatenate((previous[:,:,1:],raw[:,:,None,20:22]),axis=2)
                delta = next_[:,:,:,0]*previous[:,:,:,1]-next_[:,:,:,1]*previous[:,:,:,0]
                self.assertTrue((delta>=0).all())
                self.assertTrue((hist[:,:,0,2:]==0).all())
                self.assertTrue((hist[:,:,:,3]<=256).all())
                np.testing.assert_array_equal(delta[:,:,:4]>0,hist[:,:,1:,3]>0)
                age = hist[:,:,:,2]
                self.assertTrue(np.where(hist[:,:,1:,3]>0,age[:,:,1:]<256,
                                         age[:,:,1:]==age[:,:,:-1]+256).all())

    def test_reactive_boundaries(self):
        x = np.zeros((4,5,4))
        x[:,:,2] = [[0,8,9,9,9],[0,9,4,9,9],[0,9,9,9,9],[0,9,9,9,7]]
        np.testing.assert_array_equal(analyze.reactive(x,8), [1,2,5,4])
        np.testing.assert_array_equal(analyze.reactive(x,-1), [0]*4)
        np.testing.assert_array_equal(analyze.reactive(x,-6), [5]*4)

    def test_terminal_data_and_heldout_means(self):
        used=set()
        for label in ('','fresh_'):
            rows = np.loadtxt(label+'choices.csv',delimiter=',',skiprows=1,dtype=int)
            report = json.loads(Path(label+'results.json').read_text())
            for t, raw in enumerate(self.data[label]):
                stats = report[str(t)]
                ids = np.arange(5000,6000) if label else np.arange(1160)
                seeds = set(7000000+t*10000+ids)
                self.assertFalse(used & seeds)
                used.update(seeds)
                actions = rows[rows[:,0]==t]
                np.testing.assert_array_equal(actions[:,1],ids if label else ids[660:])
                if not label:
                    raw=raw[660:]
                y=raw[:,:,20]/raw[:,:,21]
                idx=np.arange(len(y))
                np.testing.assert_allclose(y.mean(0),stats['means'],rtol=0,atol=1e-13)
                self.assertEqual(stats['clock'],replicate.CLOCKS[t])
                if label:
                    self.assertTrue((actions[:,2]==stats['clock']).all())
                for name,k in zip(('trees','reactive','oracle'),actions[:,-3:].T):
                    self.assertTrue(((0<=k)&(k<=5)).all())
                    value=y[idx,k]
                    if name=='oracle':
                        np.testing.assert_array_equal(value,y.max(1))
                    d=value-y[:,stats['clock']]
                    self.assertAlmostEqual(value.mean(),stats[name]['mean'],places=13)
                    self.assertAlmostEqual(d.mean(),stats[name]['gain'],places=13)
                    self.assertEqual((d>0).sum(),stats[name]['wins'])
                    self.assertEqual((d<0).sum(),stats[name]['losses'])

    def test_frozen_decisions(self):
        old = np.loadtxt('choices.csv',delimiter=',',skiprows=1,dtype=int)
        fresh = np.loadtxt('fresh_choices.csv',delimiter=',',skiprows=1,dtype=int)
        for t, data in enumerate(self.data['fresh_']):
            clock,threshold,models=replicate.freeze(t,self.data[''][t],old)
            features,_=analyze.inputs(t,data)
            stop=np.full(len(data),5)
            for j in reversed(range(5)):
                pred=models[j].predict(features[:,j]).reshape(len(data),-1)
                stop[(pred<=0).all(axis=1)]=j
            a=fresh[fresh[:,0]==t]
            np.testing.assert_array_equal(a[:,3],stop)
            np.testing.assert_array_equal(a[:,4],analyze.reactive(features,threshold))

    def test_resampling_support(self):
        indices=np.array(list(itertools.product([0,1],repeat=2)),dtype=int)
        # Five identical two-row blocks. Enumerate balanced draws of this pair
        # to recover the sign and support of its two-point paired contrast.
        result=replicate.paired(np.tile([0.,1.],5),np.tile([1.,0.],5),np.tile(indices,(1,5)))
        self.assertAlmostEqual(result['gain'],0)
        self.assertEqual(result['blocks'],[0.]*5)
        np.testing.assert_allclose(result['ci'],[-.925,.925])


if __name__=='__main__':
    unittest.main()
