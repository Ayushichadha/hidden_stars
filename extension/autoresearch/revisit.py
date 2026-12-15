from pathlib import Path
import itertools,sys,json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from probes14 import _metric

DIMS={14:4,15:4,16:4,17:8,18:15,19:4,25:5}
def trial(i,seed):
    r=np.random.default_rng(seed)
    x=r.standard_normal(DIMS[i])
    z=r.standard_normal((24,DIMS[i]))
    sign=-1 if i==19 else 1
    def batch(x,u,local,noise):
        for e in noise:
            y=x+.23*e if local else e
            v=sign*_metric(i,y)
            if v>u:x,u=y,v
        return x,u
    s=sign*_metric(i,x)
    mid=[batch(x,s,b,z[:12]) for b in (0,1)]
    leaves=[batch(y,t,b,z[12:]) for y,t in mid for b in (0,1)]
    return [s,*[v for _,v in mid+leaves]],np.stack([p for p,v in leaves])

def generate(i):
    seeds=10000000+1000*i+np.arange(768)
    u,x=map(np.stack,zip(*(trial(i,int(seed)) for seed in seeds)))
    assert np.isfinite(u).all()
    np.savez_compressed(f'data/revisit_{i}.npz',seeds=seeds,u=u,x=x)
    return i

def fit(u,th):
    first=(u[:,0]>th[0]).astype(int)
    last=(u[:,1:3]>th[1]).astype(int)
    programs=[]
    for bit in (0,1):
        options=[]
        for a in (0,1):
            mask=first==bit
            rules=[]
            value=0.
            for b in (0,1):
                subset=mask & (last[:,a]==b)
                totals=u[subset,3+2*a:5+2*a].sum(0)
                rules.append(int(totals.argmax()))
                value+=totals.max()
            options.append((value,[a]+rules))
        programs.append(max(options,key=lambda x:x[0])[1])
    return programs

def deploy(u,th,prog):
    paths=[]
    for row in u:
        first,lo,hi=prog[int(row[0]>th[0])]
        second=hi if row[first+1]>th[1] else lo
        paths.append(2*first+second)
    return np.array(paths)

def initial(u):
    best=-np.inf
    idx=np.arange(len(u))
    for cut in np.unique(u[:,0]):
        b=(u[:,0]>cut).astype(int)
        if min(b.sum(),len(u)-b.sum())<16:continue
        plan=np.array([u[b==j,3:].sum(0).argmax() for j in (0,1)])
        score=u[idx,3+plan[b]].mean()
        if score>best:best=score;ans=(cut,plan)
    return ans

def analyze(i):
    u=np.load(f'data/revisit_{i}.npz')['u']
    train,test=u[:256],u[256:]
    th=[np.median(train[:,0]),np.median(train[:,1:3])]
    prog=fit(train,th)
    path=deploy(test,th,prog)
    idx=np.arange(len(test))
    y=test[:,3:]
    live=y[idx,path]
    bit=(test[:,0]>th[0]).astype(int)
    mapping=np.array(list(itertools.product(range(4),repeat=2)))
    routed=y[idx[:,None],mapping.T[bit]]
    hcut,hplan=initial(train)
    stronger=y[idx,hplan[(test[:,0]>hcut).astype(int)]]
    d=live[:,None]-routed
    gain=d.mean(0)
    rng=np.random.default_rng(10900+i)
    weights=rng.multinomial(512,[1/512]*512,20000)/512
    width=np.quantile((weights@d-gain).max(1),1-.05/7)
    best_hist=deploy(test,th,fit(test,th))
    choice=mapping[routed.mean(0).argmax()]
    conv=lambda v:float((-1 if i==19 else 1)*v.mean())
    return dict(id=i,thresholds=th,policy=prog,clock_means=[conv(v) for v in y.T],
        live=conv(live),initial=conv(routed[:,routed.mean(0).argmax()]),best_assignment=choice.tolist(),
        real_split=conv(stronger),empirical_history=conv(y[idx,best_hist]),oracle=conv(y.max(1)),
        live_vs_real=float((live-stronger).mean()),changed=int((path!=choice[bit]).sum()),
        min_gain=float(gain.min()),lower=float(gain.min()-width),counts=np.bincount(path,minlength=4).tolist())

if __name__=='__main__':
    if '--regenerate' in sys.argv:
        with ProcessPoolExecutor(3) as pool:
            for i in pool.map(generate,DIMS):print(i,flush=True)
    rows=[analyze(i) for i in DIMS]
    Path('revisit.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print(r['id'],r['min_gain'],r['lower'],r['live_vs_real'])
