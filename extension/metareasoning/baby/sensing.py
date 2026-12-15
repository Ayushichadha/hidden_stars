"""Exact empirical finite-history sensing for paired irreversible switch schedules."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
UNIT = 10000
COSTS = [0, 10, 25, 50, 100, 200, 500]
LEVELS = ['GoToObjMazeS4', 'GoToObjMazeS6', 'GoToOpen', 'GoTo']
RULES = ['clock','initial','always','selective','shuffled']


def load(path):
    with np.load(ROOT / path) as f:
        x, y = f['x'], f['y'].astype(int)
        z = np.where(x[...,0] < 0, -1, 2*(x[...,10]>=0) + (x[...,6]>=2))
        return z, y, int(f['start'])


def fit(z, y, price=0, mode='selective'):
    """Return integer scaled total utility and a tree. Only training labels enter here."""
    n, h = z.shape
    assert y.shape == (n,h+1) and np.all(z[:,0]>=0)
    assert mode in RULES[:-1]

    def clock(rows,t):
        totals = y[rows,t:].sum(axis=0)
        best = int(totals.argmax())
        return int(totals[best])*UNIT, ('commit',t+best)

    def solve(rows,t):
        if t == h:
            return clock(rows,h)
        active = z[rows,t] >= 0
        ended, rows = rows[~active], rows[active]
        assert np.all(y[ended,t:] == y[ended,h,None])
        offset = int(y[ended,h].sum())*UNIT
        if not len(rows):
            return offset, ('commit',h)
        default = clock(rows,t)
        branches = {}
        observed = -price*len(rows) if t else 0
        for s in np.unique(z[rows,t]):
            group = rows[z[rows,t]==s]
            if mode == 'initial':
                result = clock(group,t)
            else:
                stop = ((int(y[group,t].sum())*UNIT, ('commit',t))
                        if mode=='always' else clock(group,t))
                future, plan = solve(group,t+1)
                result = max(stop,(future,('skip',plan)),key=lambda r:r[0])
            observed += result[0]
            branches[int(s)] = result[1]
        read = (observed,('read',branches,default[1]))
        if mode=='selective' and t:
            future, plan = solve(rows,t+1)
            read = max(default,(future,('skip',plan)),read,key=lambda r:r[0])
        return offset+read[0], read[1]

    if mode=='clock':
        return clock(np.arange(n),0)
    return solve(np.arange(n),0)


def deploy(plan,z,always=False):
    """No labels. A query mask records the four paid boundaries in low-to-high order."""
    h = z.shape[1]
    paths = np.full(len(z),h,dtype=int)
    masks = np.zeros(len(z),dtype=int)
    fallback = np.zeros(len(z),dtype=int)
    for i,row in enumerate(z):
        p = plan
        for t in range(h):
            if row[t] < 0:
                break
            if p[0]=='read':
                if t:
                    masks[i] |= 1<<(t-1)
                if int(row[t]) not in p[1]:
                    fallback[i] = 1
                p = p[1].get(int(row[t]),p[2])
            if p[0]=='commit':
                paths[i] = p[1]
                # For a missing branch, always-read continues to pay through
                # the committed switch, unless the mission has ended.
                if always and fallback[i]:
                    for j in range(t+1,min(p[1]+1,h)):
                        if row[j]<0:
                            break
                        masks[i] |= 1<<(j-1)
                break
            assert p[0]=='skip'
            p = p[1]
    reads = np.array([int(q).bit_count() for q in masks])
    return paths,reads,masks,fallback


def shuffled(z,rng):
    out = z.copy()
    for g in np.unique(z[:,0]):
        for t in range(1,z.shape[1]):
            ids = np.flatnonzero((z[:,0]==g)&(z[:,t]>=0))
            out[ids,t] = rng.permutation(z[ids,t])
    return out


def train():
    z,y,_ = load('inputs/fresh_fit.npz')
    models = []
    for a,b in zip(z,y):
        rules = {}
        for k in ['clock','initial','always',*COSTS]:
            p = k if isinstance(k,int) else 0
            v,m = fit(a,b,p,'selective' if isinstance(k,int) else k)
            path,n,_,_ = deploy(m,a,k=='always')
            assert int(b[np.arange(len(a)),path].sum())*UNIT-p*n.sum()==v
            rules[k] = m
        models.append(rules)
    return models


def evaluate(models,source,tag):
    z,y,start = load(source)
    n = z.shape[1]
    assert (len(z),n,start) == (4,800,75000) if tag=='new' else (len(z),n,start)==(4,2000,60000)
    rng = np.random.default_rng(3905)
    draws = np.random.default_rng(920504)
    perm = [shuffled(a,rng) for a in z]
    records = []
    with gzip.open(ROOT / (tag+'_traces.csv.gz'),'wt') as f:
        w = csv.writer(f)
        w.writerow(['cost','level','seed','rule','switch','success','reads','mask','fallback'])
        for p in COSTS:
            stats = np.zeros((4,len(RULES),n,3))
            for j,m in enumerate(models):
                for k,r in enumerate(RULES):
                    tree = m[p if k>=3 else r]
                    path,reads,mask,fallback = deploy(tree,perm[j] if k==4 else z[j],r=='always')
                    hit = y[j,np.arange(n),path]
                    stats[j,k] = np.stack((hit,reads,hit-p*reads/UNIT),axis=1)
                    w.writerows((p/UNIT,j,start+j*100000+i,r,8*path[i],hit[i],reads[i],
                                 mask[i],fallback[i]) for i in range(n))
            means = stats.mean(axis=2)
            row = dict(cost=p/UNIT,table={r:means[:,k].mean(0).tolist()
                                          for k,r in enumerate(RULES)},
                       by_level=means.tolist(), contrasts={})
            # Paired bootstrap directly over the unique net differences per level.
            for k in [1,0,2,4]:
                diff = stats[:,3,:,2]-stats[:,k,:,2]
                r = dict(estimate=float(diff.mean()))
                if k!=4:  # One shuffle couples missions within strata.
                    samples = np.zeros(10000)
                    for layer in diff:
                        v,count = np.unique(np.rint(layer*UNIT).astype(int),return_counts=True)
                        samples += draws.multinomial(n,count/n,size=10000)@v
                    r['interval'] = np.quantile(samples/(UNIT*4*n),[.025,.975]).tolist()
                row['contrasts'][RULES[k]] = r
            records.append(row)
    (ROOT/(tag+'.json')).write_text(json.dumps(records,indent=2)+'\n')
    for row in records:
        print(tag,row['cost'],np.round(list(row['table'].values()),6).tolist(),
              row['contrasts']['initial'])


if __name__=='__main__':
    models = train()
    (ROOT/'plans.json').write_text(json.dumps(models,indent=2)+'\n')
    if '--fit-only' not in sys.argv:
        evaluate(models,'heldout.npz','new')
        evaluate(models,'inputs/fresh_test.npz','reanalysis')
