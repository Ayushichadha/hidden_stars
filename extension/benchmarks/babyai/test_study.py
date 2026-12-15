import unittest
import csv
import json
from pathlib import Path
import numpy as np
import gymnasium as gym
from collect import CLOCKS, LEVELS, record
from analyze import interval,reactive,selected


class BabyAI(unittest.TestCase):
    def test_seeds(self):
        seeds=set()
        for split in ('pilot','train','tune','test'):
            d=np.load(split+'.npz')
            for j in range(4):
                start=int(d['start'])+100000*j
                batch=set(range(start,start+int(d['n'])))
                self.assertFalse(seeds & batch)
                seeds.update(batch)
        self.assertEqual(len(seeds),4800)

    def test_replay(self):
        d=np.load('test.npz')
        for j,env_id in enumerate(LEVELS):
            env=gym.make(env_id)
            for i in [0,50,499]:
                y,x,a=record(env,50000+100000*j+i)
                for k,observed in zip('yxa',(y,x,a)):
                    np.testing.assert_array_equal(observed,d[k][j,i])
            env.close()

    def test_prefixes(self):
        for split in ('pilot','train','tune','test'):
            data=np.load(split+'.npz')
            y,a,x=data['y'],data['a'],data['x']
            for j,t in enumerate(CLOCKS[:-1]):
                np.testing.assert_array_equal(a[:,:,j,:t],a[:,:,-1,:t])
                done=x[:,:,j,0]<0
                self.assertTrue(np.all(y[:,:,j][done]==y[:,:,-1][done]))

    def test_analytic(self):
        y=np.load('test.npz')['y']
        data=json.loads(Path('results.json').read_text())
        with open('decisions.csv') as f:
            rows=list(csv.DictReader(f))
        choices={}
        for name in data['rates']:
            actions=np.array([CLOCKS.index(int(r[name])) for r in rows]).reshape(4,500)
            choices[name]=np.stack([selected(v,a) for v,a in zip(y,actions)])
            self.assertAlmostEqual(choices[name].mean(), data['rates'][name][-1])
        np.testing.assert_array_equal(choices['oracle'],y.max(2))
        for name in data['relative_to']:
            self.assertEqual(interval(choices['learned']-choices[name]),data['relative_to'][name])

    def test_reactive(self):
        x=np.full((2,5,14),-1)
        x[0,3,10]=2
        x[0,3,6]=4
        np.testing.assert_array_equal(reactive(x,(2,4)),[3,5])


if __name__ == "__main__":
    unittest.main()
