from pathlib import Path
import numpy as np,itertools,sys,json
ROOT=Path(__file__).resolve().parent
SIGNS=np.array([(1,)+x for x in itertools.product([-1,1],repeat=9)],dtype=np.int16).T
def evaluate(a):
    p=a@SIGNS
    mx=abs(p).max(axis=0)
    m=mx.min()
    return (int(m),-int((mx==m).sum())),p,mx==m
def search(seed,plan):
    rng=np.random.default_rng(seed)
    tape=rng.choice(np.array([-1,1],np.int16),size=(9,10,10))
    noises=rng.random((8,5))
    a=tape[0]
    v,p,ok=evaluate(a)
    trace=[v]
    for t,letter in enumerate(plan):
        u=noises[t]
        b=a.copy()
        def draw(n,s):return int(n*u[s])
        def pick(arr,s):return arr[draw(len(arr),s)]
        pos=draw(100,0)
        if letter=='R':b=tape[t+1]
        else:
            if letter=='D':
                r=(pos//10+1+draw(9,1))%10
                b[r,draw(10,2)]*=-1
            if letter=='T':
                j=pick(np.flatnonzero(ok),1)
                r=pick(np.flatnonzero(abs(p[:,j])==v[0]),2)
                choices=np.flatnonzero(abs(p[r,j]-2*a[r]*SIGNS[:,j])>v[0])
                if len(choices):pos=10*r+pick(choices,3)
            if letter=='W':
                i,j=np.where((abs(p)==v[0]) & ok[None,:])
                votes=np.zeros((10,10),int)
                np.add.at(votes,i,abs(p[i,j,None]-2*a[i]*SIGNS[:,j].T)>v[0])
                if votes.max():pos=pick(np.flatnonzero(votes==votes.max()),1)
            b.flat[pos]*=-1
        w,d,s=evaluate(b)
        if w>v:a,v,p,ok=b,w,d,s
        trace.append(v)
    return a,np.array(trace)
def dev(plan):
    traces=np.stack([search(97300000+i,plan)[1] for i in range(128)])
    v=traces[:,-1]
    return dict(score=float(v[:,0].mean()/np.sqrt(10)),minimizers=float(-v[:,1].mean()),high=int((v[:,0]>=4).sum()),trajectory=traces[:,:,0].mean(0).tolist())
if __name__=='__main__':
    sid=sys.argv[1];args=sys.argv[2:]
    assert sid in ('S1','S2','B1','B2')
    path=ROOT/(sid+'.json')
    history=json.loads(path.read_text()) if path.exists() else []
    assert len(args)==(16 if sid[0]=='B' else 2) and len(history)+len(args)//2<=8
    for plan,why in zip(args[::2],args[1::2]):
        assert len(plan)==8 and set(plan)<=set('RLDTW') and plan not in [r['plan'] for r in history] and 2<len(why)<360
        row=dict(plan=plan,hypothesis=why,**dev(plan))
        print(row)
        history.append(row)
    path.write_text(json.dumps(history,indent=2)+'\n')
    print('Trials completed:',len(history))
