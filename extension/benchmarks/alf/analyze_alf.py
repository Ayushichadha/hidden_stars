"""All downstream analysis runs offline from public-feature records and outcome tables."""
from pathlib import Path
import sys
import csv
import random
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from collect import STOPS

BUDGETS=(12,20,50)
NR_ACTIONS=len(STOPS)


def reduce_records(raw,expected):
    items=[json.loads(line) for line in open(raw)]
    assert len(items)==expected and len({r['key'] for r in items})==expected
    x=np.full((expected,5,25),-1.)
    times=[]
    scene=[]
    kinds=[]
    for i,r in enumerate(items):
        scene.append(int(r['key'].split('/')[0].split('-')[-1]))
        kinds.append(r['task'])
        fs=r['features']
        x[i,:len(fs)]=fs
        traces=[r['traces'][str(k)] for k in STOPS]
        assert len(fs)==sum(t<len(traces[-1]['actions']) for t in STOPS[:-1])
        for k,tr in zip(STOPS,traces):
            assert tr['actions'][:k]==traces[-1]['actions'][:k]
            assert 0<len(tr['actions'])<=50
        times.append([len(tr['actions']) if tr['won'] else 51 for tr in traces])
    return dict(x=x,times=np.array(times,dtype=int),scene=np.array(scene),kind=np.array(kinds))


def split(scene):
    ids=sorted(set(scene))
    random.Random(712).shuffle(ids)
    return np.isin(scene,ids[:2*len(ids)//3])


def reactive(x,m):
    fire=(x[:,:,1]>=m)&(x[:,:,5]==0)&(x[:,:,0]>=0)
    return np.where(fire.any(1),fire.argmax(1),5)


def fit(seen):
    tr=split(seen['scene'])
    x,y=seen['x'],(seen['times']<=12).astype(int)
    models=[]
    for j,k in enumerate(STOPS[:-1]):
        active=tr&(x[:,j,0]>=0)
        target=y[active,j+1:]-y[active,j,None]
        model=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,random_state=331+k)
        models.append(model.fit(x[active,j],target if j<4 else target.ravel()))
    vx,vy=x[~tr],y[~tr]
    clock=max([5,0,1,2,3,4],key=lambda j:vy[:,j].sum())
    rule=max([99,0,1,2,3,4,6,8],key=lambda m:vy[np.arange(len(vy)),reactive(vx,m)].sum())
    return models,clock,rule


def learned(x,models):
    a=np.full(len(x),5)
    for j,model in enumerate(models):
        active=np.flatnonzero((a==5)&(x[:,j,0]>=0))
        if len(active):
            f=model.predict(x[active,j]).reshape(len(active),-1)
            a[active[f.max(1)<=0]]=j
    return a


def agent_ids(seed=729,offset=0):
    order=list(range(134))
    random.Random(seed).shuffle(order)
    a=np.full(134,5)
    for batch in [1,2]:
        ids=list(map(int,Path(f'batch{batch+offset}.txt').read_text().strip().split(',')))
        assert len(ids)==len(set(ids)) and all(67*(batch-1)<i<=67*batch for i in ids)
        for i in ids:a[order[i-1]]=1
    return a


def score(seen,test,agent=False):
    models,c,m=fit(seen)
    x,y,sc,task=[test[k] for k in ['x','times','scene','kind']]
    assert not set(seen['scene']) & set(sc)
    n=len(y)
    a=dict(never=np.full(n,5),immediate=np.zeros(n,int),at2=np.ones(n,int),
           clock=np.full(n,c),reactive=reactive(x,m),trees=learned(x,models))
    if agent:
        a['agent']=agent_ids()
        a['repeat']=agent_ids(1701,2)
    result=dict(clock=STOPS[c],min_inspected=m,fit_n=int(split(seen['scene']).sum()),
                tune_n=int((~split(seen['scene'])).sum()))
    for budget in BUDGETS:
        win=(y<=budget).astype(int)
        stats=dict(clocks=win.sum(0).tolist(),oracle=int(win.max(1).sum()))
        for name,k in a.items():
            val=win[np.arange(n),k]
            d=val-win[:,c]
            stats[name]=dict(solves=int(val.sum()),rescues=int((d>0).sum()),losses=int((d<0).sum()),
                             changed=int((k!=c).sum()),mean_commands=np.minimum(y[np.arange(n),k],budget).mean(),
                             scenes={str(i):[int((sc==i).sum()),int(val[sc==i].sum()),int(d[sc==i].sum())] for i in np.unique(sc)},
                             excluding=[d[sc!=i].mean() for i in np.unique(sc)],
                             tasks={str(i):[int((task==i).sum()),int(val[task==i].sum()),int(d[task==i].sum())] for i in np.unique(task)})
        result[budget]=stats
    with open('choices.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','scene','task',*['steps'+str(k) for k in STOPS],*a])
        for i in range(n):w.writerow([i,sc[i],task[i],*y[i],*[STOPS[v[i]] for v in a.values()]])
    return result


if __name__=='__main__':
    if len(sys.argv)==3:
        for filename,n,out in zip(sys.argv[1:],[140,134],['seen','unseen']):
            np.savez_compressed(out+'.npz',**reduce_records(filename,n))
    result=score(np.load('seen.npz'),np.load('unseen.npz'),Path('batch2.txt').exists())
    Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['clock'],result['min_inspected'],result['fit_n'])
    for b in BUDGETS:
        print(b, result[b]['clocks'],result[b]['oracle'],{k:v['solves'] for k,v in result[b].items() if isinstance(v,dict)})
