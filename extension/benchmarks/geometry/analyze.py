"""Verify constructions independently, then estimate paired changes in terminal quality."""
import json
from itertools import combinations
from pathlib import Path
import tempfile
import subprocess
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def verify(task,coords):
    points=tuple(zip(*[iter(map(int,coords))]*3))
    assert len(points)==[16,14,11][task] and all(0<=v<=10000 for p in points for v in p)
    if task!=1: assert all(p[2]==0 for p in points)
    if task==2:
        assert all(x+y<=10000 for x,y,z in points)
        determinants=[abs(a*(e-h)+d*(h-b)+g*(b-e))
                      for (a,b,_),(d,e,_),(g,h,_) in combinations(points,3)]
        return min(determinants),10**8
    distances=[sum((x-y)**2 for x,y in zip(a,b)) for a,b in combinations(points,2)]
    return min(distances),max(distances)


def parse(lines):
    records=[np.empty((1160,6,22+3*n),dtype=np.int32) for n in [16,14,11]]
    keys=set()
    for line in lines:
        t,i,k,*row=map(int,line.split())
        assert 0<=t<3 and 0<=i<1160 and 0<=k<6 and (t,i,k) not in keys
        keys.add((t,i,k))
        records[t][i,k]=row
    assert len(keys)==3*1160*6
    np.savez_compressed('constructions.npz',**{str(k):v for k,v in enumerate(records)})


def inputs(t,data):
    for row in data.reshape(-1,data.shape[-1]):
        assert tuple(row[20:22])==verify(t,row[22:])
    y=data[:,:,20]/data[:,:,21]
    for k in range(5):
        assert np.array_equal(data[:,k,:4*(k+1)],data[:,5,:4*(k+1)])
    p=data[:,5,:20].reshape(-1,5,4)
    score=p[:,:,0]/p[:,:,1]
    diff=np.diff(score,axis=1,prepend=score[:,0:1])
    assert (diff>=0).all()
    return np.stack([score,p[:,:,2],p[:,:,3],diff],axis=-1),y


def fit(x,y,t):
    models=[]
    for j in range(5):
        reg=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=20,random_state=450+t*5+j)
        delta=y[:,j+1:]-y[:,j,None]
        models.append(reg.fit(x[:,j],delta if j<4 else delta.ravel()))
    return models


def decide(x,models):
    k=np.full(len(x),5)
    for j,reg in enumerate(models):
        a=np.flatnonzero(k==5)
        if len(a):
            val=reg.predict(x[a,j]).reshape(len(a),-1)
            k[a[val.max(1)<=0]]=j
    return k


def reactive(x,c):
    if c<0:return np.full(len(x),-c-1)
    stop=x[:,:,2]<=c
    stop[:,0]=False
    return np.where(stop.any(1),stop.argmax(1),5)


def study(x,y,t):
    u,v=x[480:660],y[480:660]
    ix=np.arange(len(v))
    c=v.mean(0).argmax()
    r=max([0,1,2,4,8,16,32,-1,-6],key=lambda q:v[ix,reactive(u,q)].sum())
    models=fit(x[:480],y[:480],t)
    a,b=x[660:],y[660:]
    choices=dict(trees=decide(a,models),reactive=reactive(a,r),oracle=b.argmax(1))
    result=dict(clock=int(c),threshold=r,means=b.mean(0).tolist(),maximum=float(b.max()))
    for name,k in choices.items():
        z=b[np.arange(len(k)),k]
        d=z-b[:,c]
        rng=np.random.default_rng(530+t)
        boots=d[rng.integers(0,len(k),(10000,len(k)))].mean(1)
        result[name]=dict(mean=z.mean(),gain=d.mean(),ci=np.quantile(boots,[.025,.975]).tolist(),
                          wins=int((d>0).sum()),losses=int((d<0).sum()),counts=np.bincount(k,minlength=6).tolist())
    return result,np.column_stack(list(choices.values()))


def main():
    if '--regenerate' in sys.argv:
        subprocess.run(['sha256sum','-c','design.sha256'],check=True)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['g++','-O3','-std=c++17','worker.cpp','-o',tmp+'/run'],check=True)
            parse(subprocess.check_output([tmp+'/run']).splitlines())
    data=np.load('constructions.npz')
    result={}
    rows=[]
    for t in range(3):
        x,y=inputs(t,data[str(t)])
        result[t],actions=study(x,y,t)
        rows.extend(np.column_stack([np.full(500,t),np.arange(660,1160),actions]))
    np.savetxt('choices.csv',rows,fmt='%d',delimiter=',',header='task,id,trees,reactive,oracle',comments='')
    Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
