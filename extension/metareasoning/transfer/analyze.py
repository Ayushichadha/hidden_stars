from pathlib import Path
import numpy as np
import gzip,json,sys,itertools
BASE=Path(__file__).resolve().parent
for p in ['cap','theory']:sys.path.insert(0,str(BASE.parent/p))
import policy
from run_math import verify
from frontier import frontier,summary

def load(path,h):
    with gzip.open(path) as f:rows=json.load(f)
    z=np.array([[int(v[1]>=h) for v in r['prefix']] for r in rows])
    y=np.array([[len(s) for s in r['solutions']] for r in rows])
    return z,y

def band(d):
    a,c=np.unique(np.rint(100*d).astype(int),axis=0,return_counts=True)
    assert np.allclose(d,np.rint(100*d)/100)
    rng=np.random.default_rng(94610234)
    return float(np.quantile(np.concatenate([((rng.multinomial(len(d),c/len(d),500) @ (a/100.)/len(d))-d.mean(0)).max(1) for _ in range(40)]),.95))

def evaluate():
    price=.01
    fitted=[policy.fit(*load(BASE.parent/'cap/train.json.gz',37),price)[0],
            policy.fit(*load(BASE/'train.json.gz',28),price)[0]]
    x,y=load(BASE/'test.json.gz',28)
    assert len(x)==8192
    ids=np.arange(len(x))
    actions=list(itertools.product(range(6),repeat=2))
    init=y[ids[:,None],np.array(actions).T[x[:,0]]]
    testbest=int(init.mean(0).argmax())
    out={'best_map':actions[testbest],'best_initial':init.mean(0)[testbest],
         'frontier':summary(frontier(x,y),len(x))}
    rng=np.random.default_rng(94665111)
    w=x.copy()
    for j in range(2):
        idx=ids[x[:,0]==j];w[idx,1:]=x[rng.permutation(idx),1:]
    a,b=policy.reactive(x)
    rt=y[ids,a];charged=rt-price*b
    traces={'threshold':a,'x':x,'y':y,'permuted':w}
    out['threshold']={'gross':rt.mean(),'net':charged.mean(),'reads':b.mean()}
    diffs={'threshold_gross_over_initial':rt[:,None]-init}
    for name,fit in zip(['transfer','target'],fitted):
        t,q,h=policy.deploy(fit,x)
        v=y[ids,t];net=v-price*q
        u,r,_=policy.deploy(fit,w)
        traces.update({name:t,name+'_reads':q,name+'_trace':np.array(h),name+'_permuted':u})
        out[name]=dict(gross=v.mean(),net=net.mean(),reads=q.mean(),counts=np.bincount(t,minlength=6).tolist(),
                       permuted_net=(y[ids,u]-price*r).mean())
        diffs[name+'_over_initial']=net[:,None]-init
        diffs[name+'_over_threshold']=(net-charged)[:,None]
    d=np.column_stack(list(diffs.values()))
    assert d.shape==(8192,110)
    width=band(d)
    out['width']=width
    for k,m in diffs.items():
        g=m.mean(0)
        out[k]=dict(gain=g.min(),lower=g.min()-width,all=g.tolist())
    np.savez_compressed(BASE/'paths.npz',**traces)
    (BASE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,r in out.items():print(k,str(r)[:132])
if __name__=='__main__':evaluate()
