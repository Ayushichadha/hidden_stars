from pathlib import Path
import numpy as np
import json,sys
from loop import ROOT,SHAPE,radii
from matched import pair
from controllers import fit,rules,notation
from reference import scorer
from scipy.spatial.distance import pdist
from concurrent.futures import ProcessPoolExecutor

def check(x,val):
    r=radii(x)
    a,b=np.triu_indices(len(x),1)
    assert (r>=0).all() and (x>=r[:,None]).all() and (1-x>=r[:,None]).all()
    assert (np.hypot(*(x[a]-x[b]).T)+1e-14>=r[a]+r[b]).all()
    assert abs(val-sum(r))<1e-12

def build(args):
    n,base=args
    SHAPE[36]=(n,2)
    ref=scorer(36,base)
    seeds=7000000+n*1000+np.arange(640)
    raw=[]
    u=[]
    sample=[]
    err=0.
    for j,seed in enumerate(seeds):
        sides=pair(36,seed)
        raw.append([s[1] for s in sides])
        u.append([s[2] for s in sides])
        for states,_,values in sides:
            for x,val in zip(states[16:],values[16:]):
                check(x,val)
                if j%32==0:
                    err=max(err,abs(ref(x)-val))
                    sample.append(x)
    assert err<1e-10
    np.savez_compressed(ROOT/'data'/f'pack_{n}.npz',seeds=seeds,raw=raw,u=u,sample=sample,error=err)
    return n

def report(n):
    p=np.load(ROOT/'data'/f'pack_{n}.npz')
    u=p['u']
    raw=p['raw']
    loc=u[:128,:,1].mean(0)
    assert loc[0]<loc[1]
    test=u[128:]
    stage=np.broadcast_to([0,15],(512,2))
    score=np.where(test[:,:,1]>(loc.sum()/2),15,0)
    learned=[]
    for j in (0,1):
        regs,initial=fit(36,dict(u=u[:128,j],raw=raw[:128,j]))
        pr,_=rules(36,dict(u=test[:,j],raw=raw[128:,j],seeds=p['seeds'][128:]),(regs,initial,0))
        learned.append(pr['trees'])
    paths=dict(age=stage,score=score,feedback=np.stack(learned,1))
    y=test[:,:,16:]
    v={k:np.take_along_axis(y,a[:,:,None],axis=2)[:,:,0].mean(1) for k,a in paths.items()}
    common=y.mean(1)
    means=common.mean(0)
    idx=int(means.argmax())
    rng=np.random.default_rng(92000+n)
    w=rng.multinomial(512,[1/512]*512,20000)/512
    stats=dict(n=n,loc=loc.tolist(),correct=int((stage==score).sum()),winner=notation(idx),best=means[idx],
               means=means.tolist(),oracle=y.max(2).mean(),reference_checks=len(p['sample']),max_error=float(p['error']))
    for k,a in v.items():
        d=a[:,None]-(common if k!='feedback' else v['age'][:,None])
        est=d.mean(0)
        width=np.quantile((w@d-est).max(1),1-.05/9)
        stats[k]=dict(mean=a.mean(),min_gain=est.min(),lower=est.min()-width,vs_age=(a-v['age']).mean(),
                  changed=int((paths[k]!=stage).sum()),vs_age_ci=np.quantile(w@(a-v['age']),[.025,.975]).tolist())
    np.savez_compressed(ROOT/'data'/f'pack_decisions_{n}.npz',**paths)
    return stats

if __name__=='__main__':
    sizes=[12,26,32]
    if len(sys.argv)>1:
        with ProcessPoolExecutor(3) as pool:print(list(pool.map(build,[(n,Path(sys.argv[1])) for n in sizes])))
    records=list(map(report,sizes))
    (ROOT/'packing.json').write_text(json.dumps(records,indent=2)+'\n')
    for r in records:print(r['n'],r['correct'],r['winner'],r['age'],r['score'],r['feedback'])
