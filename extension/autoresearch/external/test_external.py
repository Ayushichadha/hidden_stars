"""Offline checks for supplied records. Run with python -m unittest test_external."""
import csv
import gzip
import hashlib
import itertools
import json
import math
import unittest
import numpy as np

if __package__:
    from . import pilot
else:
    import pilot


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows={slug:json.loads(gzip.decompress((pilot.HERE/(slug+'.json.gz')).read_bytes()))
                  for slug in pilot.TASKS}

    def test_metadata(self):
        with (pilot.HERE/'tao.csv').open() as fp:
            tao=list(csv.DictReader(fp))
        self.assertEqual(len(tao),145)
        self.assertEqual(len({q['url'] for q in tao}),145)
        self.assertEqual(sorted(q['slug'] for q in tao if q['group']=='new pilot'),['10c','98a'])
        with (pilot.HERE/'arena.csv').open() as fp:
            arena=list(csv.DictReader(fp))
        api=json.loads((pilot.HERE/'arena-api.json').read_text())
        hashes=json.loads((pilot.HERE/'arena-digests.json').read_text())
        self.assertEqual(len(arena),27)
        self.assertEqual({q['slug'] for q in arena},{q['slug'] for q in api})
        self.assertEqual(set(hashes),{q['slug'] for q in api})
        self.assertEqual(sum(int(q['tests']) for q in arena),35)
        for q in arena:
            results=json.loads(q['scores'])
            self.assertEqual(len(results),int(q['finite']))
            self.assertTrue(all(math.isfinite(v) for v in results.values()))
        for line in (pilot.HERE/'plan.sha256').read_text().splitlines():
            sha,name=line.split()
            self.assertEqual(hashlib.sha256((pilot.HERE/name).read_bytes()).hexdigest(),sha)

    def test_replay(self):
        summary=json.loads((pilot.HERE/'summary.json').read_text())
        seen=set()
        for slug in pilot.TASKS:
            data=self.rows[slug]['data']
            for key,start,n in [('tune',0,96),('test',1000,256)]:
                items=data[key]
                self.assertEqual(len(items),n)
                for ix in (0,n-1):
                    self.assertEqual(json.loads(json.dumps(pilot.simulate(slug,start+ix))),items[ix])
                for item in items:
                    self.assertNotIn(item['seed'],seen)
                    seen.add(item['seed'])
                    paths=item['schedules']
                    self.assertEqual(len(paths),5)
                    for t,path in enumerate(paths):
                        self.assertEqual(path['prefix'][:t+1],paths[4]['prefix'][:t+1])
                        scores=path['prefix']+[path['terminal']]
                        self.assertEqual(scores,sorted(scores))
            stats,choices=pilot.analyze(slug,data)
            self.assertEqual(json.loads(json.dumps(dict(stats,verified=1760))),summary[slug])
            self.assertEqual(choices,self.rows[slug]['choices'])

    def test_integers(self):
        for values in self.rows[pilot.BOARD]['data'].values():
            for item in values:
                for path in item['schedules']:
                    p=np.array(path['solution']['points'])
                    self.assertEqual(len(p),path['terminal'][0])
                    self.assertTrue(((p>=0)&(p<=74)).all())
                    self.assertEqual(len(np.unique(p,axis=0)),len(p))
                    # Independent exact determinant check, grouping triples by first point.
                    for i in range(len(p)-2):
                        x,y=(p[i+1:]-p[i]).T
                        crossed=np.outer(x,y)
                        self.assertEqual((crossed==crossed.T).sum(),len(x))
        signs=np.array(list(itertools.product([-1,1],repeat=10)),dtype=np.int16)
        for values in self.rows[pilot.MATRIX]['data'].values():
            for item in values:
                for path in item['schedules']:
                    m=np.array(path['solution']['matrix'])
                    self.assertEqual(m.shape,(10,10))
                    self.assertTrue((abs(m)==1).all())
                    v=abs(signs@m.T).max(axis=1)
                    self.assertEqual([v.min(),-(v==v.min()).sum()//2],path['terminal'])

    def test_no_future_signal(self):
        for slug in pilot.TASKS:
            x,_=pilot.arrays(self.rows[slug]['data']['test'])
            d=json.loads((pilot.HERE/'summary.json').read_text())[slug]
            for rule in d['rules'].values():
                first=pilot.act(x,rule)
                for t in range(3):
                    changed=x.copy()
                    changed[:,t+1:]=1000000
                    np.testing.assert_array_equal(first<=t,pilot.act(changed,rule)<=t)


if __name__=='__main__':
    unittest.main()
