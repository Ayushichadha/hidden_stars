"""Recompute price curve, decision paths and simultaneous paired contrasts."""
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import numpy as np

from generate import FIRST, N
from policy import COSTS,data,deploy,fit,reactive
from run_math import verify

PAIRS=list(product(range(6),repeat=2))
PRIMARY=.01

def read(name):
    with gzip.open(name+'.json.gz','rb') as f:
        return json.load(f)

def write(name,obj):
    text=json.dumps(obj,indent=2)+'\n'
    if name.endswith('.gz'):
        raw=json.dumps(obj,separators=(',',':')).encode()
        Path(name).write_bytes(gzip.compress(raw,mtime=0))
    else:
        Path(name).write_text(text)

def check_plan():
    for line in Path('plan.sha256').read_text().splitlines():
        expected,filename=line.split()
        if expected != hashlib.sha256(Path(filename).read_bytes()).hexdigest():
            raise ValueError(filename)

def audit(rows):
    if [r['seed'] for r in rows] != list(range(FIRST,FIRST+N)):
        raise ValueError('wrong seeds')
    for r in rows:
        if len(r['solutions'])!=6:
            raise ValueError('wrong clock count')
        for s in r['solutions']:
            verify('cap5',s)
        # The size seen before each decision is the record among proposals strictly before it.
        for t,p in enumerate(r['prefix']):
            if p[1]!=max([p[0]]+r['restarts'][:4*t]):
                raise ValueError('inconsistent observed prefix')

def initial(x,y):
    return y[np.arange(len(y))[:,None],np.array(PAIRS).T[x[:,0]]]

def simultaneous(delta):
    # All 73 paired differences are exact multiples of 0.01.
    integer=np.rint(delta*100).astype(int)
    assert np.allclose(integer/100.,delta,atol=1e-11,rtol=0)
    unique,counts=np.unique(integer,axis=0,return_counts=True)
    rows=unique/100.
    rng=np.random.default_rng(820914)
    n=len(delta)
    center=integer.mean(axis=0)/100.
    maxima=[]
    for _ in range(40):
        reps=rng.multinomial(n,counts/n,size=500)
        maxima.append((reps@rows/n-center).max(axis=1))
    return float(np.quantile(np.concatenate(maxima),.95))

def summary(t,q,y,c,base,react):
    v=y[np.arange(len(y)),t]
    net=v-c*q
    return dict(mean=v.mean(),queries=q.mean(),net=net.mean(),
                counts=np.bincount(t,minlength=6).tolist(),query_counts=np.bincount(q,minlength=5).tolist(),
                vs_best_initial=(net-base).mean(),vs_threshold=(net-react).mean())

def analyze(train,test):
    u,v=data(train)
    x,y=data(test)
    j=int(initial(u,v).mean(axis=0).argmax())
    maps=initial(x,y)
    k=int(maps.mean(axis=0).argmax())
    base=maps[:,k]
    a,b=reactive(x)
    r=y[np.arange(len(y)),a]
    curve=[]
    policies={}
    paths=dict(seeds=[row['seed'] for row in test],threshold=a.tolist())
    for c in COSTS:
        pol,value=fit(u,v,c)
        policies[str(c)]=pol
        t,q,h=deploy(pol,x)
        paths[str(c)]=dict(clock=t.tolist(),queries=q.tolist(),history=h)
        react=r-c*b
        row=summary(t,q,y,c,base,react)
        curve.append(dict(cost=c,fit_value=value,threshold_net=react.mean(),**row))
        if c==PRIMARY:
            net=y[np.arange(len(y)),t]-c*q
            delta=np.column_stack([net[:,None]-maps,net-react,r[:,None]-maps])
            adj=simultaneous(delta)
            groups=[('DP vs initial',slice(0,36)),('DP vs threshold',slice(36,37)),('threshold gross vs initial',slice(37,73))]
            band={}
            center=delta.mean(axis=0)
            for name,s in groups:
                val=center[s]
                band[name]=dict(gain=min(val),lower=min(val)-adj,all_gains=val.tolist())
            fixed=dict(training_map=PAIRS[j],value=maps[:,j].mean(),dp_net_gain=(net-maps[:,j]).mean())
            # Per-time common uniform draws. Only acquired bits influence deployment.
            rng=np.random.default_rng(820915)
            uniform=rng.random((len(x),4))
            noise=[]
            for rate in [.10,.25,.50]:
                perturbed=x.copy()
                perturbed[:,1:]^=(uniform<rate)
                tn,qn,hn=deploy(pol,perturbed)
                paths['noise_'+str(rate)]=dict(clock=tn.tolist(),queries=qn.tolist(),history=hn)
                noise.append(dict(flip=rate,**summary(tn,qn,y,c,base,react)))
    result=dict(n=len(x),train_n=len(u),verified=int(y.size),initial_control=fixed,
                best_initial=PAIRS[k],best_initial_mean=base.mean(),
                initial_means=maps.mean(axis=0).tolist(),clocks=y.mean(axis=0).tolist(),
                threshold_mean=r.mean(),threshold_queries=b.mean(),
                threshold_counts=np.bincount(a,minlength=6).tolist(),
                primary_price=PRIMARY,band_width=adj,contrasts=band,curve=curve,noise=noise)
    return result,policies,paths

if __name__=='__main__':
    check_plan()
    test=read('test')
    audit(test)
    out,policies,paths=analyze(read('train'),test)
    write('results.json',out)
    write('policies.json',policies)
    write('decisions.json.gz',paths)
    for k,v in out['contrasts'].items():
        print(k,v['gain'],v['lower'])
    for row in out['curve']+out['noise']:
        print(row.get('cost',row.get('flip')),row['mean'],row['queries'],row['vs_best_initial'],row['vs_threshold'])
