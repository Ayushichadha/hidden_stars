"""A four-round optimization worker and its complete tree of potential histories."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from itertools import product
import json, sys, time
from pathlib import Path

TASKS={2:'Sidon convolution',3:'Indicator convolution',33:'Thomson energy',34:'Tammes distance',
       36:'Circle radii',39:'Beat the average',41:'Inscribed hull',61:'Ring loading'}
SHAPE={2:(32,),3:(32,),33:(16,3),34:(16,3),36:(12,2),39:(12,),41:(16,3),61:(6,2)}
SIGN={i:(-1 if i in (2,33) else 1) for i in TASKS}
SPLITS={'fit':(1000,128),'valid':(2000,64),'test':(5000,256)}
SIGNS=np.array(list(product([False,True],repeat=6)))
ROOT=Path(__file__).resolve().parent
def radii(x):
    d=squareform(pdist(x))
    np.fill_diagonal(d,np.inf)
    return np.minimum(np.minimum(x,1-x).min(1),.5*d.min(1))*(1-1e-12)

def score(i,x):
    # Return utility, higher always better.
    if i in (2,3):
        y=np.convolve(x,x)
        if i==2:return -2*len(x)*y.max()/x.sum()**2
        return (2*y.dot(y)+y[1:].dot(y[:-1]))/(3*y.sum()*y.max())
    if i==33:return -(1/pdist(x)).sum()
    if i==34:return pdist(x).min()
    if i==36:return radii(x).sum()
    if i==39:
        y=np.convolve(x,np.convolve(x,x)).cumsum()
        return x[1:].dot(y[1:2*len(x)-2:2])
    if i==41:return ConvexHull(x).volume
    if i==61:
        z=np.where(SIGNS,x[:,1],-x[:,0])
        return np.abs(2*z.cumsum(1)[:,:-1]-z.sum(1,keepdims=True)).max(1).min()
    raise KeyError(i)

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def init(i,r):
    shape=SHAPE[i]
    if i in (33,34,41):
        x=unit(r.normal(size=shape))
        if i==41:x[:4]=unit(np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]))
    elif i==61:x=r.dirichlet([1,1,1],6)[:,:2]
    elif i in (2,3,39):x=r.dirichlet(np.ones(shape[0]))
    else:x=r.uniform(.04,.96,shape)
    return x

def proposal(i,x,j,noise,fine):
    y=x.copy()
    if i in (2,3,39):
        y[j]*=np.exp(noise*(.20 if fine else 1.4))
        y/=y.sum()
    elif i in (33,34,41):
        y[j]=unit(x[j]+noise*(.066 if fine else .73))
    elif i==36:
        y[j]=np.clip(x[j]+noise*(.026 if fine else .26),.001,.999)
    elif i==61:
        uv=np.clip(x[j]+noise*(.035 if fine else .35),0,1)
        y[j]=uv/max(1.,uv.sum())
    return y

def generate(i,seed,path=None,warm=False):
    """Heap indices. Root 1, wide left and fine right. Leaves 16..31."""
    r=np.random.default_rng(seed)
    x=init(i,r)
    dims=SHAPE[i]
    if warm:
        u=score(i,x)
        for _ in range(240):
            j=r.integers(4 if i==41 else 0,dims[0])
            y=proposal(i,x,j,r.normal(size=dims[1:]),False)
            v=score(i,y)
            if v>u:x,u=y,v
    indices=r.integers(4 if i==41 else 0,dims[0],(4,6))
    noise=r.normal(size=(4,6)+dims[1:])
    trials=np.zeros((32,6))
    states=np.zeros((32,)+dims)
    states[1]=x
    trials[1]=score(i,x)
    tips=np.zeros(32)
    tips[1]=trials[1,0]
    for h in range(2,32):
        t=h.bit_length()-2
        if path is not None and (path>>(3-t))+2**(t+1)!=h:continue
        x,u=states[h//2],tips[h//2]
        for k in range(6):
            cand=proposal(i,x,indices[t,k],noise[t,k],h%2)
            v=score(i,cand)
            trials[h,k]=v
            if v>u:x,u=cand,v
        states[h],tips[h]=x,u
    assert np.isfinite(trials).all()
    return states,trials,tips

def build(split):
    warm=split.startswith('warm_')
    start,n=SPLITS[split.removeprefix('warm_')]
    start+=10000*warm
    out=ROOT/'data'
    out.mkdir(exist_ok=True)
    stats={}
    for i in TASKS:
        tick=time.perf_counter()
        seeds=np.arange(start,start+n)+100000*i
        xs,raw,values=map(np.stack,zip(*(generate(i,s,warm=warm) for s in seeds)))
        assert (values[:,2:]>=np.repeat(values[:,1:16],2,axis=1)).all()
        np.savez_compressed(out/f'{i}_{split}.npz',seeds=seeds,x=xs,raw=raw,u=values)
        stats[i]=round(time.perf_counter()-tick,4)
        print(split,i,stats[i],flush=True)
    (out/f'cost_{split}.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    for split in sys.argv[1:]: build(split)
