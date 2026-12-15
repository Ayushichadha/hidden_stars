"""Policy fitting sees only fit and validation tapes. Trees predict fine minus wide."""
from loop import TASKS,ROOT
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
import json

def notation(p):
    return format(p,'04b').replace('0','W').replace('1','F')

def read(i,split):
    with np.load(ROOT/'data'/f'{i}_{split}.npz') as d:
        return {k:d[k] for k in ('u','raw','seeds')}

def evidence(d,h):
    # Uses only initial score and prior selected branches.
    u=d['u']
    history=[]
    for p in range(1,h.bit_length()):
        node=h>>(h.bit_length()-p-1)
        last=u[:,node//2]
        raw=d['raw'][:,node]
        seq=np.column_stack([last,raw])
        accepted=raw>np.maximum.accumulate(seq,axis=1)[:,:-1]
        history.append((node%2,u[:,node]-last,accepted.sum(1),np.std(raw,axis=1)))
    return history

def features(d,h):
    u=d['u']
    values=[u[:,1],u[:,h],u[:,h]-u[:,1]]
    for a,g,c,s in evidence(d,h):
        values.extend([np.full(len(u),a),g,c,s])
    return np.column_stack(values)

def model(seed):
    return ExtraTreesRegressor(n_estimators=80,min_samples_leaf=16,random_state=seed,n_jobs=1)

def fit(i,train):
    # At each stage learn a contrast under the learned suffix.
    u=train['u']
    v=u.copy()
    regs={}
    for t in reversed(range(4)):
        nodes=range(2**t,2**(t+1))
        x=np.concatenate([features(train,h) for h in nodes])
        y=np.concatenate([v[:,2*h+1]-v[:,2*h] for h in nodes])
        reg=regs[t]=model(900+i*5+t).fit(x,y)
        for h,q in zip(nodes,np.split(reg.predict(x),len(nodes))):
            v[:,h]=np.where(q>0,v[:,2*h+1],v[:,2*h])
    initial=model(700+i).fit(u[:,1:2],u[:,16:]-u[:,1:2])
    return regs,initial

def develop(i,prefix=''):
    train=read(i,prefix+'fit')
    dev=read(i,prefix+'valid')
    regs,initial=fit(i,train)
    plan=int(dev['u'][:,16:].mean(0).argmax())
    return regs,initial,plan

def rules(i,d,bundle,codex=None):
    regs,initial,plan=bundle
    n=len(d['u'])
    x=d['u'][:,1:2]
    policies={'wide':np.zeros(n,int),'fine':np.full(n,15,int),'clock':np.full(n,plan,int),
              'random':np.array([np.random.default_rng(int(s)+10000000).integers(16) for s in d['seeds']]),
              'initial':initial.predict(x).argmax(1)}
    trace={}
    for name in ['trees','stall','memory']+(['codex'] if codex else []):
        path=np.ones(n,int)
        log=[]
        for t in range(4):
            details=[None]*n
            prior=path.copy()
            for h in np.unique(prior):
                idx=np.where(prior==h)[0]
                hist=evidence(d,int(h))
                if name=='trees':
                    stat=regs[t].predict(features(d,int(h))[idx])
                    choice=stat>0
                elif name=='stall':
                    stat=hist[-1][2][idx] if hist else np.zeros(len(idx))
                    choice=np.where(stat==0,1-h%2,h%2) if t else np.zeros(len(idx))
                elif name=='memory':
                    # Beta(1,1) posterior mean acceptance rate. Unseen arms have rate 1/2.
                    arm=[]
                    for a in [0,1]:
                        counts=[c[idx] for b,g,c,s in hist if b==a]
                        arm.append((np.ones(len(idx))+sum(counts))/(2+6*len(counts)))
                    stat=arm[1]-arm[0]
                    choice=stat>0
                else:
                    pairs=[codex(i,float(x[k,0]),[(int(a),float(g[k]),int(c[k]),float(s[k])) for a,g,c,s in hist]) for k in idx]
                    choice=np.array([int(v[0]) for v in pairs])
                    stat=[v[1] for v in pairs]
                assert np.isin(choice,[0,1]).all()
                path[idx]=2*h+choice
                for k,val in zip(idx,stat):
                    details[k]=val if isinstance(val,str) else float(val)
            log.append(details)
        policies[name]=path-16
        trace[name]=list(zip(*log))
    return policies,trace

def dev_summary():
    report={}
    for i,task in TASKS.items():
        d=read(i,'valid')
        u=d['u']
        b=develop(i)
        p,_=rules(i,d,b)
        scale=u[:,1].std()
        best=(u[:,16:].mean(0)-u[:,1].mean())/scale
        report[i]=dict(task=task,initial_mean=float(u[:,1].mean()),initial_sd=float(scale),
             top4={notation(k):round(best[k],3) for k in np.argsort(-best)[:4]},
             gain_sd={k:round(float((u[np.arange(len(a)),a+16]-u[:,1]).mean()/scale),3) for k,a in p.items()})
    (ROOT/'development.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':dev_summary()
