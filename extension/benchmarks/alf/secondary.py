import json
from pathlib import Path
import sys
import numpy as np
from analyze_alf import split
sys.path.insert(0,'..')
from prefix import apply,train_prefix,audit


def encode(x):
    return np.where(x[:,:,0]<0,-1,2*(x[:,:,5]>0)+(x[:,:,13]>0))


def main():
    s=np.load('seen.npz')
    t=np.load('unseen.npz')
    fit=split(s['scene'])
    z=encode(s['x'])
    y=(s['times']<=12).astype(int)
    params=[np.inf,80,40,20,10,1]
    models=[train_prefix(z[fit],y[fit],m) for m in params]
    scores=[int(y[~fit][np.arange((~fit).sum()),apply(model,z[~fit])].sum()) for model in models]
    best=int(np.argmax(scores))
    u=encode(t['x'])
    a=apply(models[best],u)
    sol=(t['times']<=12).astype(int)
    result=audit(u,sol)
    full=np.unique(t['x'].reshape(-1,25),axis=0,return_inverse=True)[1].reshape(u.shape)
    result.update(initial=audit(np.repeat(u[:,[0]],5,axis=1),sol)['prefix'],
                  full=audit(np.where(u<0,-1,full),sol)['prefix'],support=str(params[best]),
                  tuning=scores,solved=int(sol[np.arange(len(a)),a].sum()),choices=a.tolist())
    Path('secondary.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='choices'})


if __name__=='__main__':main()
