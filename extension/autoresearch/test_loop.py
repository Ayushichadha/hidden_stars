"""Audit the locked files, per-row decisions and measured endpoints offline."""
import gzip, hashlib, itertools, json, unittest
from pathlib import Path
import numpy as np
from loop import generate, TASKS, SIGN, score
from controllers import read,features
from routing import learn,choose
from revisit import deploy,fit,_metric

def readjson(name):
    return json.loads(Path(name+'.json').read_text())

class Evidence(unittest.TestCase):
    def test_freezes(self):
        for f in Path('.').glob('*.sha256'):
            for line in f.read_text().splitlines():
                sha,fn=line.split()
                self.assertEqual(hashlib.sha256(Path(fn).read_bytes()).hexdigest(),sha)
    def test_inventory(self):
        for k in ('inventory','screen','routing'):
            self.assertEqual([r['id'] for r in readjson(k)],list(range(1,68)))
        for r in readjson('screen'):
            self.assertEqual(len(r['trials']),5)
            self.assertEqual(r['a_wins']+r['b_wins']+r['ties'],5)
        self.assertEqual(sum(r['checked'] for r in readjson('reference')),65536)
        self.assertTrue(all(r['max_error']<1e-9 for r in readjson('reference')))
    def test_routing(self):
        for r,q in zip(readjson('routing'),readjson('screen')):
            i=r['id']
            x=np.load(f'data/routing_{i}.npy')
            self.assertEqual(x.shape,(120,3))
            sign=1 if q['sense']=='max' else -1
            fixed,rule=learn(x[:40,0],sign*x[:40,1:])
            self.assertEqual((fixed,rule),(r['fixed'],r['rule']))
            v=choose(x[40:,0],rule)
            self.assertAlmostEqual(x[np.arange(40,120),v+1].mean(),r['router_mean'])
            self.assertAlmostEqual(sign*(r['router_mean']-r['fixed_mean']),r['gain'])
        for r in readjson('followup'):
            i=r['id']
            plan=readjson('routing')[i-1]['rule']
            x=np.load(f'data/follow_{i}.npy')
            self.assertEqual(x.shape,(512,3))
            self.assertAlmostEqual(x[np.arange(512),1+choose(x[:,0],plan)].mean(),r['router'])
    def test_prefix(self):
        for i in TASKS:
            d=read(i,'test')
            x=features(d,5)
            d['u'][:,6:]=9999
            d['raw'][:,6:]=-1
            np.testing.assert_array_equal(features(d,5),x)
            for warm in [False,True]:
                tape=np.load('data/%s_%stest.npz'%(i,'warm_' if warm else ''))
                for j,path in [(0,6),(255,13)]:
                    states,raw,u=generate(i,tape['seeds'][j],path,warm)
                    for t in range(5):
                        h=2**t+(path>>(4-t))
                        np.testing.assert_allclose(states[h],tape['x'][j,h],atol=1e-12)
                        np.testing.assert_allclose(raw[h],tape['raw'][j,h],atol=1e-12)
                        self.assertAlmostEqual(u[h],tape['u'][j,h])
    def test_logs(self):
        rows=[json.loads(line) for line in Path('edits.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),2560)
        for offset in range(0,len(rows),80):
            parent=['W']*4
            for x in rows[offset:offset+80]:
                self.assertEqual(x['parent'],parent)
                if x['decision']=='retain':
                    self.assertGreater(x['delta_from_parent'],0)
                    parent=x['trial']
        summary={(r['regime'],r['task']):r for r in readjson('comparison')}
        values={}
        with gzip.open('decisions.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line)
                k=r['regime'],r['id']
                if k not in values:values[k]=read(k[1],('warm_' if k[0]=='warm' else '')+'test')
                tape=values[k]
                j=r['seed']-int(tape['seeds'][0])
                self.assertTrue(0<=j<256)
                nodes=[1]
                for act in r['plan']:nodes.append(2*nodes[-1]+(act=='F'))
                self.assertEqual(nodes,r['nodes'])
                self.assertEqual(tape['u'][j,nodes].tolist(),r['utilities'])
                group=summary[k[0],TASKS[k[1]]]['policies'][r['policy']]
                group.setdefault('observed',[]).append(SIGN[k[1]]*r['utilities'][-1])
        for x in summary.values():
            for p in x['policies'].values():
                self.assertEqual(len(p['observed']),256)
                self.assertAlmostEqual(np.mean(p['observed']),p['mean'])
                self.assertAlmostEqual(p['frequency']+p['assignment'],p['gain'])
    def test_handoff(self):
        for r in readjson('matched'):
            i=r['id']
            d=np.load(f'data/{i}_pairs.npz')
            a=np.load(f'data/{i}_assignment.npz')
            self.assertTrue((d['u'][:,1,1]>=d['u'][:,0,1]).all())
            for name,v in r['rules'].items():
                y=np.take_along_axis(d['u'],a[name][...,None]+16,axis=-1)
                self.assertAlmostEqual(v['mean'],SIGN[i]*y.mean())
    def test_packing(self):
        for r in readjson('packing'):
            n=r['n']
            d=np.load(f'data/pack_{n}.npz')
            a=np.load(f'data/pack_decisions_{n}.npz')
            u=d['u'][128:]
            self.assertTrue((u[:,1,1]>=u[:,0,1]).all())
            self.assertEqual(len(d['sample']),640)
            self.assertEqual(r['correct'],int((a['age']==a['score']).sum()))
            for name in ('age','score','feedback'):
                self.assertAlmostEqual(r[name]['mean'],np.take_along_axis(u,a[name][...,None]+16,axis=-1).mean())
    def test_revisit(self):
        for r in readjson('revisit'):
            i=r['id']
            d=np.load(f'data/revisit_{i}.npz')
            a=d['u']
            self.assertEqual(a.shape,(768,7))
            self.assertTrue((a[:,3:]>=a[:,[1,1,2,2]]).all())
            for row in [0,300,767]:
                for j,x in enumerate(d['x'][row]):
                    self.assertAlmostEqual(a[row,3+j],_metric(i,x)*(-1 if i==19 else 1))
            self.assertEqual(fit(a[:256],r['thresholds']),r['policy'])
            # Exhaust all two-node contingent subplans per initial bit.
            for b in (0,1):
                sub=a[256:][(a[256:,0]>r['thresholds'][0])==b]
                p=fit(sub,r['thresholds'])
                vals=[sub[np.arange(len(sub)),3+deploy(sub,r['thresholds'],[g,g])].sum()
                      for g in itertools.product((0,1),repeat=3)]
                self.assertAlmostEqual(max(vals),sub[np.arange(len(sub)),3+deploy(sub,r['thresholds'],p)].sum())
