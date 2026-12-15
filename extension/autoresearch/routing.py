import json, sys, time
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from screen import module

def choose(x,rule):
    if rule['threshold'] is None:return np.full(len(x),rule['low'],int)
    return np.where(x<=rule['threshold'],rule['low'],1-rule['low'])

def learn(x,y):
    n=len(x)
    fixed=int(y.mean(0).argmax())
    rule=dict(threshold=None,low=fixed)
    best=y[:,fixed].mean()
    for v in np.unique(x):
        m=x<=v
        if not 8<=m.sum()<=n-8:continue
        for left in (0,1):
            val=np.where(m,y[:,left],y[:,1-left]).mean()
            if val>best+1e-13*max(1.,abs(best)):
                rule=dict(threshold=float(v),low=left)
                best=val
    return fixed,rule

def calculate(i,sign,raw):
    x=raw[:,0]
    y=sign*raw[:,1:]
    fixed,rule=learn(x[:40],y[:40])
    x,y=x[40:],y[40:]
    policy=choose(x,rule)
    selected=y[np.arange(len(x)),policy]
    diff=selected[:,None]-y
    gains=diff.mean(0)
    gen=np.random.default_rng(6810+i)
    boots=np.concatenate([diff[gen.integers(len(x),size=(1000,len(x)))].mean(1) for _ in range(50)])
    width=np.quantile(np.max(boots-gains,axis=1),1-.05/67)
    d=diff[:,fixed]
    eps=1e-10*np.maximum(1,np.abs(y).max(1))
    return dict(id=i,fixed=fixed,rule=rule,fixed_mean=float(sign*y[:,fixed].mean()),router_mean=float(sign*selected.mean()),
                gain=float(np.mean(d)),ci=np.quantile(boots[:10000,fixed],[.025,.975]).tolist(),
                min_gain=float(gains.min()),lower=float(gains.min()-width),changed=int((policy!=fixed).sum()),
                wins=int((d>eps).sum()),losses=int((d<-eps).sum()),distinct=int(len(np.unique(x))),
                a_wins=int((y[:,0]-y[:,1]>eps).sum()),b_wins=int((y[:,1]-y[:,0]>eps).sum()))

def task(i):
    func=module(i).run
    raw=[]
    errors=[]
    for seed in [*range(100,140),*range(200,280)]:
        try:
            row=func(i,seed)
            sign=1 if row['sense']=='max' else -1
            scores=np.array([row[k] for k in ('start','a','b')],float)
            assert np.isfinite(scores).all() and (sign*(scores[1:]-scores[0])>=-1e-10).all()
            raw.append(scores)
        except Exception as exc:errors.append((seed,repr(exc)))
    if errors:return {'id':i,'errors':errors},None
    a=np.array(raw)
    return calculate(i,sign,a),a

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for r,data in pool.map(task,range(1,68)):
            if data is not None:np.save('data/routing_%d.npy'%r['id'],data)
            rows.append(r)
            print(r['id'],r.get('gain'),r.get('errors',[])[:3],flush=True)
    Path('routing.json').write_text(json.dumps(rows,indent=2)+'\n')
