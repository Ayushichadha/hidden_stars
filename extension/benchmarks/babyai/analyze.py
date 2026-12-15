"""Fit and evaluate the specified policies with paired seed-level resampling."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from collect import LEVELS,CLOCKS

GRID=[(-1,-1),(0,-1)] + [(d,a) for d in (0,1,2,3,4,6,10,99) for a in (0,1,2,3,4,6,8,12,16)]


def reactive(x,rule):
    d,a=rule
    if a==-1: return np.full(len(x),5 if d==-1 else 0)
    triggers=(x[:,:,10]>=0)&(x[:,:,10]<=d)&(x[:,:,6]>=a)
    return np.where(triggers.any(1),triggers.argmax(1),5)


def train(x,y,j):
    models=[]
    for t in range(5):
        keep=x[:,t,0]>=0
        targets=y[keep,t+1:]-y[keep,t,None]
        if t==4: targets=targets.ravel()
        model=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=20,random_state=2700+10*j+8*t)
        models.append(model.fit(x[keep,t],targets))
    return models


def choose(x,models):
    choice=np.full(len(x),5)
    for t,model in enumerate(models):
        offered=np.flatnonzero((choice==5)&(x[:,t,0]>=0))
        if len(offered):
            pred=model.predict(x[offered,t]).reshape(len(offered),-1)
            choice[offered[pred.max(1)<=0]]=t
    return choice


def selected(y,choice):
    return y[np.arange(len(y)),choice]


def interval(diff):
    # Exact paired-resample law for the ternary per-seed contrast.
    rng=np.random.default_rng(961)
    n=len(diff[0])
    draws=[]
    for level in diff:
        counts=np.bincount(level+1,minlength=3)
        freqs=rng.multinomial(n,counts/n,size=10000)
        draws.append((freqs[:,2]-freqs[:,0])/n)
    boot=np.vstack([*draws,np.mean(draws,axis=0)])
    both=[*diff,diff.ravel()]
    return [dict(gain=float(d.mean()),wins=int((d>0).sum()),losses=int((d<0).sum()),
                 ci=np.quantile(b,[.025,.975]).tolist()) for d,b in zip(both,boot)]


def main():
    data={}
    for split,start,n in [('train',5000,480),('tune',10000,180),('test',50000,500)]:
        raw=np.load(split+'.npz')
        assert raw['start']==start and raw['n']==n
        data[split]=raw['x'],raw['y']
    result=dict(levels=LEVELS,clocks=CLOCKS,selected=[],rates={},relative_to={},fixed_by_split={})
    for split,(_,y) in data.items(): result['fixed_by_split'][split]=y.mean(1).tolist()
    all_values={}
    with open('decisions.csv','w') as f:
        writer=csv.writer(f)
        for j in range(len(LEVELS)):
            fit,valid,test=[[part[j] for part in data[split]] for split in ('train','tune','test')]
            clock=int(valid[1].sum(0).argmax())
            rule=max(GRID,key=lambda r:selected(valid[1],reactive(valid[0],r)).sum())
            result['selected'].append(dict(clock=CLOCKS[clock],rule=list(rule)))
            x,y=test
            actions=dict(door=np.full(len(x),0),frontier=np.full(len(x),5),clock=np.full(len(x),clock),
                         reactive=reactive(x,rule),learned=choose(x,train(*fit,j)),oracle=y.argmax(1))
            for k,a in actions.items(): all_values.setdefault(k,[]).append(selected(y,a))
            if not j: writer.writerow(['level','seed',*['y'+str(k) for k in CLOCKS],*actions])
            for i in range(len(y)):
                writer.writerow([LEVELS[j],50000+100000*j+i,*y[i],*[CLOCKS[v[i]] for v in actions.values()]])
    values={name:np.stack(v) for name,v in all_values.items()}
    for name,v in values.items():
        result['rates'][name]=v.mean(1).tolist()+[v.mean()]
    for name in ('clock','reactive','frontier','door'):
        result['relative_to'][name]=interval(values['learned']-values[name])
    result['reactive_minus_clock']=interval(values['reactive']-values['clock'])
    print(result['selected'])
    print(result['rates'])
    print(result['relative_to'])
    Path('results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
