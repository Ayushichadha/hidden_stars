"""Fit on endpoint starts only. Estimation conditions on those fixed fits."""
import numpy as np
import csv
import json
from pathlib import Path
from generate import SIZES,BUDGETS,LEVELS

COSTS=[0.,.001,.005]

def split_rule(u):
    x=u[:,0]
    y=u[:,3:]
    order=np.argsort(x)
    left=np.cumsum(y[order],axis=0)
    idx=np.flatnonzero(np.diff(x[order])>0)
    idx=idx[(idx>=31)&(idx<len(x)-32)]
    right=left[-1]-left
    k=idx[(left[idx].max(1)+right[idx].max(1)).argmax()]
    return [float(x[order[k]]),int(left[k].argmax()),int(right[k].argmax())]


def fit(train):
    u=train.reshape(-1,7)
    cuts=np.quantile(u[:,0],[.25,.5,.75])
    bins=np.searchsorted(cuts,u[:,0])
    groups=[]
    for b in range(4):
        rows=u[bins==b]
        fixed=int(rows[:,3:].mean(0).argmax())
        options=[]
        for a in range(2):
            threshold=np.median(rows[:,1+a])
            bit=(rows[:,1+a]>threshold).astype(int)
            for flip in (0,1):
                path=2*a+(bit^flip)
                adv=rows[np.arange(len(rows)),3+path]-rows[:,3+fixed]
                options.append(dict(first=a,flip=flip,cut=float(threshold),gain=float(adv.mean())))
        groups.append(dict(fixed=fixed,query=max(options,key=lambda z:z['gain'])))
    return dict(clock=int(u[:,3:].mean(0).argmax()),cuts=cuts.tolist(),groups=groups,real=split_rule(u))


def deploy(rule,u,cost,g=None):
    bins=np.searchsorted(rule['cuts'],u[:,0])
    chosen=np.full(len(u),-1)
    asks=np.zeros(len(u),bool)
    for b,group in enumerate(rule['groups']):
        subset=bins==b
        query=group['query']
        if query['gain']<=cost:
            chosen[subset]=group['fixed']
        else:
            asks[subset]=True
            first=query['first']
            bit=(u[subset,1+first]>query['cut']).astype(int)
            if g is not None:
                bit=g.permutation(bit)
            chosen[subset]=2*first+(bit^query['flip'])
    assert (chosen>=0).all()
    return chosen,asks


def evaluate(rule,u,g):
    # One preparation level. No policy can query an unchosen midpoint.
    bins=np.searchsorted(rule['cuts'],u[:,0])
    threshold,left,right=rule['real']
    choices={'clock':np.full(len(u),rule['clock']),
             'initial':np.array([r['fixed'] for r in rule['groups']])[bins],
             'real':np.where(u[:,0]<=threshold,left,right)}
    result={}
    for c,key in zip(COSTS,['free','paid','high']):
        choices[key],q=deploy(rule,u,c)
        result[key+'_asks']=q.astype(float)
        result[key+'_net']=u[np.arange(len(u)),3+choices[key]]-c*q
    choices['shuffled'],_=deploy(rule,u,.001,g)
    for k,v in choices.items():
        result[k]=u[np.arange(len(u)),3+v]
    result['switch']=(choices['paid']!=choices['initial']).astype(float)
    return result,choices


def summarize(n,budget,rule,u,levels,weights):
    g=np.random.default_rng(n*1000+budget)
    results=[]
    paths=[]
    for row in u:
        vals,plans=evaluate(rule,row,g)
        results.append(vals)
        paths.append(plans)
    saved={k:np.stack([r[k] for r in paths]) for k in paths[0]}
    np.savez_compressed(f'actions{n}_{budget}.npz',**saved)
    def stats(label,idx):
        data={k:np.array([r[k] for r in results])[idx].mean(0) for k in results[0]}
        rows=u[idx].reshape(-1,7)
        bins=np.searchsorted(rule['cuts'],rows[:,0])
        best=sum(rows[bins==b,3:].sum(0).max() for b in range(4))/len(rows)
        stage=u[idx,:,3:].mean(1).max(1).mean()
        row=dict(size=n,budget=budget,level=label,**{k:float(v.mean()) for k,v in data.items()},
                 best_fixed=float(rows[:,3:].mean(0).max()),best_bins=float(best),best_stage=float(stage))
        for key,a,b in [('initial_gain','initial','clock'),('paid_gain','paid_net','initial')]:
            d=data[a]-data[b]
            row[key]=float(d.mean())
            if label=='unseen':
                lo=0.025/16
                lower,upper,adjlo,adjhi=np.quantile(weights@d,[.025,.975,lo,1-lo])
                row.update({key+'_lo':lower,key+'_hi':upper,key+'_adjlo':adjlo,key+'_adjhi':adjhi})
        return row
    return [stats('unseen',[1,2,3]),stats('endpoints',[0,4])]+[stats(str(k),[i]) for i,k in enumerate(levels)]


def main():
    fits={n:[fit(u) for u in np.load(f'study{n}.npz')['train']] for n in SIZES}
    Path('fits.json').write_text(json.dumps(fits,indent=2)+'\n')
    rng=np.random.default_rng(202700)
    w=rng.multinomial(1024,np.full(1024,1/1024),size=20000)/1024
    rows=[]
    for n in SIZES:
        for budget,rule,u in zip(BUDGETS,fits[n],np.load(f'study{n}.npz')['test']):
            rows.extend(summarize(n,budget,rule,u,LEVELS,w))
    with open('results.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    main()
