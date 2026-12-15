"""Cross-check disjoint generators, decisions and controls against the stored summaries."""
import gzip,json,unittest,itertools,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
for k in ['agents','cap','confirmation','transfer']:
    sys.path.insert(0,str(ROOT/k))
import session,worker,policy,confirm
def read(file):
    p=ROOT/file
    if p.suffix=='.gz':
        with gzip.open(p) as f:return json.load(f)
    return json.loads(p.read_text())
class Integration(unittest.TestCase):
    def test_aggregate_control(self):
        y=np.load('confirmation/paths.npz')
        z,b,r=confirm.rows()
        np.testing.assert_array_equal(z,y['initial_score'])
        np.testing.assert_array_equal(b,y['signals'])
        np.testing.assert_array_equal(r,y['terminal'])
        stats=read('confirmation/results.json')
        self.assertEqual(len(z),32768)
        expected=sum(r[z==s].sum(0).max() for s in set(z))/len(z)
        self.assertEqual(expected,stats['initial'])
        for key in ['0.01','0.03']:
            t,q,_=policy.deploy(read('cap/policies.json')[key],b)
            np.testing.assert_array_equal(t,y['t'+key])
            np.testing.assert_array_equal(q,y['q'+key])
            v=(r[np.arange(len(z)),t]-float(key)*q).mean()
            self.assertAlmostEqual(v-expected,stats[key]['gains'][0])
            self.assertAlmostEqual(v-stats['threshold_gross']+float(key)*stats['threshold_queries'],stats[key]['gains'][1])
    def test_max_error_factorization(self):
        rng=np.random.default_rng(147)
        z=np.repeat(np.arange(3),9)
        d=rng.normal(size=(27,6))
        for _ in range(15):
            w=(rng.multinomial(27,[1/27]*27)-1)/27
            direct=max(w@d[np.arange(27),np.array(p)[z]] for p in itertools.product(range(6),repeat=3))
            fact=sum((w[z==k]@d[z==k]).max() for k in range(3))
            self.assertAlmostEqual(direct,fact)
    def test_transfer(self):
        data=read('transfer/test.json.gz')
        self.assertEqual([r['seed'] for r in data],list(range(94600000,94608192)))
        x=np.array([[int(p[1]>=28) for p in r['prefix']] for r in data])
        a=np.load('transfer/paths.npz')
        t,q,_=policy.deploy(read('cap/policies.json')['0.01'],x)
        np.testing.assert_array_equal(t,a['transfer'])
        np.testing.assert_array_equal(q,a['transfer_reads'])
        y=np.array([[len(s) for s in r['solutions']] for r in data])
        self.assertAlmostEqual((y[np.arange(len(t)),t]-.01*q).mean(),read('transfer/results.json')['transfer']['net'])
    def test_agent_evidence(self):
        obs=[]
        for k,task in enumerate(session.TASK):
            rows=read('agents/'+task+'_test.json.gz')
            obs.append([[session.symbol(p[1],k) for p in r['prefix']] for r in rows])
            for i in [0,18,911,1023]:
                r=worker.simulate(task,session.board(k),session.seed(k,i))
                self.assertEqual(r,rows[i])
                for t in range(5):self.assertEqual(obs[k][i][t],session.prefix(k,i,t))
        out={};advice=[]
        for a,r in itertools.product('ABCDEF','12'):
            rec=read('agents/'+a+r+'.json')
            if a=='F':
                for row in rec:
                    for c,b in zip(row['cards'],row['actions']):advice.append(c[-1]==b)
            cards,paths=session.groups(a,rec,lambda k,i,t:obs[k][i][t])
            self.assertFalse(cards)
            self.assertEqual(len(paths),2048)
            out[a+r]=np.array([paths[0,i][:2] for i in range(1024)])
        self.assertEqual(advice,[True]*48)
        for s in ['C1','D1']:
            np.testing.assert_array_equal(out['B1'][:,0],out[s][:,0])
            self.assertEqual(out[s][:,1].sum(),851)
    def test_support(self):
        samples=[('cap/train.json.gz',4096),('cap/test.json.gz',8192),('transfer/train.json.gz',4096),('transfer/test.json.gz',8192),('agents/cap5_test.json.gz',1024),('agents/cycle7_test.json.gz',1024)]
        seen=set(range(96200000,96232768))
        for name,n in samples:
            ids={r['seed'] for r in read(name)}
            self.assertEqual(len(ids),n)
            self.assertFalse(seen&ids)
            seen.update(ids)
