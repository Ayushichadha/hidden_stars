"""Replay development decisions, and evaluate only the frozen schedules on new matrices."""
from trial import *
import csv,re,hashlib,math,unittest
def selected():
    for stamp in ['frozen','sealed']:
        for line in (ROOT/(stamp+'.sha256')).read_text().splitlines():
            digest,path=line.split()
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    out={}
    for name in ['S1','S2','B1','B2']:
        rec=json.loads((ROOT/(name+'.json')).read_text())
        assert len({r['plan'] for r in rec})==len(rec)==8
        out[name]=max(rec,key=lambda r:(r['score'],-r['minimizers']))['plan']
    return out
def verify(a,tr):
    assert np.all(abs(a)==1)
    vals=np.max(abs(np.array(list(itertools.product([-1,1],repeat=10)),dtype=np.int32)@a.T),axis=1)
    assert int(vals.min())==tr[-1,0] and sum(vals==vals.min())==-2*tr[-1,1]
    for u,v in zip(tr,tr[1:]):assert tuple(u)<=tuple(v)
def checkbatch(a,t):
    x=2*((np.arange(1024)[:,None]>>np.arange(10))%2)-1
    assert np.all(abs(a)==1)
    for i in range(0,len(a),32):
        v=np.max(abs(a[i:i+32].astype(np.int32)@x.T.astype(np.int32)),axis=1)
        m=v.min(1)
        np.testing.assert_array_equal(m,t[i:i+32,-1,0])
        np.testing.assert_array_equal((v==m[:,None]).sum(1),-2*t[i:i+32,-1,1])
def compute(path):
    f=(path/'web/src/lib/problems/spencer-discrepancy.ts').read_text()
    script=re.search(r'verifier: `([^`]+)`',f).group(1)
    assert hashlib.sha256(script.encode()).hexdigest()=='c14bb8b473cbed94f5605996a0082a1b998d398210d028e7fc4c1234f71db883'
    env={}
    exec(compile(script,'pinned','exec'),env)
    keep=selected()
    for name in keep:
        for r in json.loads((ROOT/(name+'.json')).read_text()):assert dev(r['plan'])['trajectory']==r['trajectory'] and dev(r['plan'])['minimizers']==r['minimizers']
    data={}
    for p in sorted(set(keep.values())|{'RRLLLLLL'}|{a*8 for a in 'RLDTW'}):
        a,t=map(np.stack,zip(*(search(97305000+i,p) for i in range(1024))))
        checkbatch(a,t)
        for m,tr in zip(a,t):
            assert env['evaluate']({'matrix':m.tolist()})==tr[-1,0]/math.sqrt(10)
        data['a'+p]=a;data['t'+p]=t
        print(p,flush=True)
    np.savez_compressed(ROOT/'heldout.npz',**data)
def summarize():
    d=np.load(ROOT/'heldout.npz')
    keep=selected()
    base=d['tWWWWWWWW'][:,-1,0]
    rows=[]
    for name in d.files:
        if not name.startswith('t'):continue
        p=name[1:];y=d[name][:,-1,0]
        delta=(y-base)/math.sqrt(10)
        values,counts=np.unique(delta,return_counts=True)
        lo,hi=np.quantile(np.random.default_rng(97803123).multinomial(len(y),counts/len(y),size=20000)@values/len(y),[.025,.975])
        rows.append(dict(plan=p,chosen_by=' '.join(k for k,v in keep.items() if v==p),mean=y.mean()/math.sqrt(10),four_or_more=int((y>=4).sum()),vs_W=delta.mean(),lo=lo,hi=hi))
    with open(ROOT/'results.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Checks(unittest.TestCase):
    def test_heldout(self):
        d=np.load(ROOT/'heldout.npz')
        for p in d.files:
            if p[0]=='t':
                a=d['a'+p[1:]];t=d[p]
                self.assertEqual(len(a),1024)
                checkbatch(a,t)
                for i in [0,109,1023]:
                    verify(a[i],t[i])
                    m,v=search(97305000+i,p[1:])
                    np.testing.assert_array_equal(m,a[i]);np.testing.assert_array_equal(v,t[i])
        for plan in selected().values():self.assertIn('a'+plan,d.files)
if __name__=='__main__':
    if len(sys.argv)>1:compute(Path(sys.argv[1]))
    summarize()
