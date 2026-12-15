from screen import module
from routing import choose
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,numpy as np,sys
IDS=[11,13,14,15,17,18,19,25,53,55,64]

def run(i):
    func=module(i).run
    rows=[func(i,seed) for seed in range(4000,4512)]
    a=np.array([[r[k] for k in ('start','a','b')] for r in rows])
    assert np.isfinite(a).all()
    np.save('data/follow_%d.npy'%i,a)
    return i

def calc(r,s):
    i=r['id']
    raw=np.load('data/follow_%d.npy'%i)
    policy=choose(raw[:,0],r['rule'])
    sign=1 if s['sense']=='max' else -1
    y=sign*raw[:,1:]
    v=y[np.arange(len(y)),policy]
    d=v[:,None]-y
    rng=np.random.default_rng(57100+i)
    boots=np.concatenate([d[rng.integers(len(v),size=(500,len(v)))].mean(1) for _ in range(100)])
    lower=np.quantile(boots,.05/22,axis=0)
    fixed=r['fixed']
    val=d[:,fixed]
    shuffled=y.mean(0)[policy].mean()
    return dict(id=i,scope=s['scope'],a=float(sign*y[:,0].mean()),b=float(sign*y[:,1].mean()),router=float(sign*v.mean()),
                gain=float(val.mean()),min_gain=d.mean(0).min(),lower=lower.tolist(),pass_both=bool(min(lower)>0),
                wins=int((val>0).sum()),losses=int((val<0).sum()),changed=int((policy!=fixed).sum()),
                b_fraction=float(policy.mean()),frequency=float(shuffled-y[:,fixed].mean()),assignment=float(v.mean()-shuffled))
if __name__=='__main__':
    routing=json.load(open('routing.json'))
    screen=json.load(open('screen.json'))
    assert [r['id'] for r in routing if r['ci'][0]>0]==IDS
    if '--regenerate' in sys.argv:
        with ProcessPoolExecutor(3) as p:
            for i in p.map(run,IDS):print(i,flush=True)
    out=[calc(routing[i-1],screen[i-1]) for i in IDS]
    Path('followup.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in out:print(r['id'],r['min_gain'],min(r['lower']),r['pass_both'])
