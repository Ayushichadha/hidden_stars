"""Match all actions to raw terminal constructions. Recompute each visible cohort."""
from session import *
import worker,csv,hashlib
def check():
    for name in ['frozen','sealed']:
        for line in (ROOT/(name+'.sha256')).read_text().splitlines():
            digest,path=line.split()
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
def load():
    return {a+r:json.loads((ROOT/(a+r+'.json')).read_text()) for a in 'ABCDEF' for r in '12'}
def collect():
    check()
    for name,rec in load().items():
        assert not groups(name[0],rec)[0]
    for k,name in enumerate(TASK):
        rows=[worker.simulate(name,board(k),seed(k,i)) for i in range(N)]
        with open(ROOT/(name+'_test.json.gz'),'xb') as f:
            f.write(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
def trained(k,z):
    x,y=data(k)
    fallback=int(y.mean(0).argmax())
    mapping={s:int(y[x[:,0]==s].mean(0).argmax()) for s in 'LEH'}
    a=[];q=[]
    for row in z:
        h=row[0];n=0
        while True:
            op=advise(k,h)[0];u=int(op[1])
            if op[0]=='K':break
            h+='-'*(u-len(h))+row[u];n+=1
        a.append(u);q.append(n)
    b=z!='L'
    t=np.where(b.any(1),b.argmax(1),5)
    return dict(fixed=(np.full(N,fallback),np.zeros(N,int)),initial=(np.array([mapping[s] for s in z[:,0]]),np.zeros(N,int)),
                threshold=(t,np.minimum(t,4)),dp=(np.array(a),np.array(q)))
def analyze():
    check()
    outcome=[];obs=[]
    for k,name in enumerate(TASK):
        with gzip.open(ROOT/(name+'_test.json.gz')) as f:rows=json.load(f)
        assert len(rows)==N and all(r['seed']==seed(k,i) for i,r in enumerate(rows))
        outcome.append(np.array([[worker.verify(name,s) for s in r['solutions']] for r in rows]))
        obs.append(np.array([[symbol(p[1],k) for p in r['prefix']] for r in rows]))
    paths={}
    for name,rec in load().items():
        cards,results=groups(name[0],rec,lambda k,i,t:obs[k][i,t])
        assert not cards and len(results)==2*N
        paths[name]=results
    table=[];log=[]
    for k,name in enumerate(TASK):
        z,y=obs[k],outcome[k];ids=np.arange(N)
        controls=trained(k,z)
        policy={a:tuple(np.array([ps[k,i][j] for i in ids]) for j in [0,1]) for a,ps in paths.items()}
        policy.update(controls)
        baseline=y[ids,controls['initial'][0]]
        for label,(t,q) in policy.items():
            v=y[ids,t]
            net=v-PRICE*q
            log.extend([name,label,seed(k,i),t[i],q[i],v[i],net[i]] for i in ids)
            table.append(dict(task=name,session=label,gross=v.mean(),reads=q.mean(),net=net.mean(),vs_initial=(net-baseline).mean(),
                              changed_vs_dp=int((t!=controls['dp'][0]).sum()),counts=' '.join(map(str,np.bincount(t,minlength=6)))))
        for a in 'ABCDEF':
            t,q=policy[a+'1'];p,r=policy[a+'2']
            print(name,a,round(((y[ids,t]+y[ids,p]-PRICE*(q+r))/2).mean(),6),'changed',int((t!=p).sum()))
    with open(ROOT/'results.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=list(table[0]));wr.writeheader();wr.writerows(table)
    with gzip.open(ROOT/'outcomes.csv.gz','wt') as f:
        wr=csv.writer(f);wr.writerow(['task','session','seed','clock','queries','gross','net']);wr.writerows(log)
    (ROOT/'panel.json').write_text(json.dumps(panel(),indent=2))
if __name__=='__main__':
    if '--generate' in sys.argv:collect()
    analyze()
