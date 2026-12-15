from pathlib import Path
import gzip,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cap'))
import policy
ROOT=Path(__file__).resolve().parent
def rows():
    parts=[]
    for j in range(32):
        with gzip.open(ROOT/f'rows{j:02}.json.gz') as f:r=json.load(f)
        assert [v['seed'] for v in r]==list(range(96200000+1024*j,96200000+1024*(j+1)))
        x,y=policy.data(r)
        parts.append(np.c_[np.array([v['prefix'][0][1] for v in r]),x,y])
    a=np.vstack(parts)
    return a[:,0],a[:,1:6],a[:,6:]
def upper(z,u,v,rng):
    # Paired maximum over all assignments. Columns of u are gains versus one clock.
    n=len(z)
    keys,c=np.unique(np.column_stack([z,u,v]),axis=0,return_counts=True)
    blocks=[np.flatnonzero(keys[:,0]==s) for s in np.unique(z)]
    m=keys[:,1:].astype(float)/100.
    samples=[]
    for _ in range(80):
        w=(rng.multinomial(n,c/n,250)-c)/n
        worst=sum((w[:,idx]@m[idx,:6]).max(1) for idx in blocks)
        samples.append(np.c_[worst,w@m[:,-1]])
    return np.quantile(np.vstack(samples),1-.05/4,axis=0)
def run():
    z,x,y=rows()
    fit=json.loads((ROOT.parent/'cap/policies.json').read_text())
    support,hist=np.unique(z,return_counts=True)
    clock=[int(y[z==s].mean(0).argmax()) for s in support]
    i=np.arange(len(x))
    init=y[i,np.array(clock)[np.searchsorted(support,z)]]
    a,b=policy.reactive(x)
    rng=np.random.default_rng(96254821)
    res=dict(n=len(y),support=support.tolist(),counts=hist.tolist(),clocks=clock,initial=init.mean(),
             threshold_gross=y[i,a].mean(),threshold_queries=b.mean())
    log=dict(initial_score=z,signals=x,terminal=y,threshold=a,initial_map=init)
    for key in ['0.01','0.03']:
        t,q,_=policy.deploy(fit[key],x)
        price=int(round(100*float(key)))
        gross=y[i,t]
        net=100*gross-price*q
        u=net[:,None]-100*y
        v=net-100*y[i,a]+price*b
        errs=upper(z,u,v,rng)
        gains=np.array([(net-100*init).mean(),v.mean()])/100.
        res[key]=dict(gross=gross.mean(),queries=q.mean(),net=net.mean()/100,
             gains=gains.tolist(),lower=(gains-errs).tolist(),counts=np.bincount(t,minlength=6).tolist())
        log.update({'t'+key:t,'q'+key:q})
    np.savez_compressed(ROOT/'paths.npz',**log)
    (ROOT/'results.json').write_text(json.dumps(res,indent=2)+'\n')
    print(res)
if __name__=='__main__':run()
