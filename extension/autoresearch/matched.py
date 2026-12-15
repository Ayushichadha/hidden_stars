"""Matched two-stage comparison, black-box evaluator calls identical after handoff."""
import numpy as np
from pathlib import Path
from loop import TASKS,ROOT,init,SHAPE,proposal,score,radii,SIGN
from controllers import develop,read,rules,notation
from reference import scorer
import json,sys

def pair(i,seed):
    rng=np.random.default_rng(seed)
    x=init(i,rng)
    first=4 if i==41 else 0
    dims=SHAPE[i]
    js=rng.integers(first,dims[0],(4,6))
    noise=rng.normal(size=(4,6)+dims[1:])
    prep=np.random.default_rng(seed+20_000_000)
    y=x.copy()
    u=score(i,y)
    for _ in range(240):
        z=proposal(i,y,prep.integers(first,dims[0]),prep.normal(size=dims[1:]),False)
        val=score(i,z)
        if val>u:y,u=z,val
    # Same future proposal streams at each depth.
    def walk(z):
        states=np.zeros((32,)+dims)
        trials=np.zeros((32,6))
        gains=np.zeros(32)
        states[1]=z
        gains[1]=score(i,z)
        trials[1]=gains[1]
        for h in range(2,32):
            prev,best=states[h//2],gains[h//2]
            t=h.bit_length()-2
            for k,(j,eps) in enumerate(zip(js[t],noise[t])):
                p=proposal(i,prev,j,eps,h%2)
                v=score(i,p)
                trials[h,k]=v
                if v>best:prev,best=p,v
            states[h]=prev
            gains[h]=best
        return states,trials,gains
    return [walk(z) for z in (x,y)]

def generate(base):
    for i in TASKS:
        ref=scorer(i,base)
        seeds=np.arange(256)+100000*i+30000
        x,raw,u=[np.stack([np.stack([b[k] for b in a]) for a in block])
                 for block in [[pair(i,s) for s in seeds]] for k in range(3)]
        assert np.all(u[:,1,1]>=u[:,0,1])
        error=max(abs(ref(v)-s) for v,s in zip(x[:,:,16:].reshape(-1,*SHAPE[i]),u[:,:,16:].ravel()))
        assert error<1e-9
        np.savez_compressed(ROOT/'data'/f'{i}_pairs.npz',seeds=seeds,x=x,raw=raw,u=u,error=error)
        print(i,error,flush=True)

def assess(i):
    p=np.load(ROOT/'data'/f'{i}_pairs.npz')
    u=p['u']
    paths=[]
    learned=[]
    loc=[]
    valid=[]
    for j,prefix in enumerate(['','warm_']):
        b=develop(i,prefix)
        paths.append(b[2])
        loc.append(read(i,prefix+'fit')['u'][:,1].mean())
        valid.append(read(i,prefix+'valid')['u'][:,16:].mean(0))
        pred,_=rules(i,dict(u=u[:,j],raw=p['raw'][:,j],seeds=p['seeds']),b)
        learned.append(pred['trees'])
    c=int(np.mean(valid,axis=0).argmax())
    y=u[:,:,16:]
    n=len(y)
    age=np.broadcast_to(paths,(n,2))
    guess=np.abs(u[:,:,1,None]-loc).argmin(-1)
    initial=np.array(paths)[guess]
    chosen=dict(clock=np.full_like(age,c),age=age,score=initial,feedback=np.stack(learned,1))
    values={k:np.take_along_axis(y,v[:,:,None],axis=2)[:,:,0].mean(1) for k,v in chosen.items()}
    plans=y.mean(1)
    out=dict(id=i,n=n,age_plans=[notation(a) for a in paths],clock=notation(c),
             hindsight=notation(plans.mean(0).argmax()),correct_stage=(guess==np.arange(2)).mean(),
             max_ref_error=float(p['error']),rules={})
    rng=np.random.default_rng(41000+i)
    weight=rng.multinomial(n,[1/n]*n,20000)/n
    for key,val in values.items():
        d=val-values['clock']
        r=out['rules'][key]=dict(mean=val.mean()*SIGN[i],gain=d.mean(),
            vs_age=(val-values['age']).mean(),vs_age_ci=np.quantile(weight@(val-values['age']),[.025,.975]).tolist())
        if key in ('age','score'):
            diff=val[:,None]-plans
            est=diff.mean(0)
            width=np.quantile((weight@diff-est).max(1),1-.05/16)
            r.update(min_gain=est.min(),width=width,lower=est.min()-width)
    np.savez_compressed(ROOT/'data'/f'{i}_assignment.npz',**chosen)
    return out

if __name__=='__main__':
    if len(sys.argv)>1:generate(Path(sys.argv[1]))
    summary=[assess(i) for i in TASKS]
    (ROOT/'matched.json').write_text(json.dumps(summary,indent=2)+'\n')
    for r in summary: print(r['id'],r['correct_stage'],r['rules']['age']['lower'],r['rules']['score']['lower'],flush=True)
