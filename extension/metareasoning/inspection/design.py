"""Development and independent evaluation. No evaluation outcomes enter fitting."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import worker
import solver

ROOT = Path(__file__).resolve().parent
BINS = [.55,.86,.97]
K, STEP, CHARGE, STAKE = 4,.07,.025,.018
METHODS = ('clock','initial','single','repeated','calendar','adaptive')
SEEDS = (846100,846200,846300)
FIT, TEST = 262144,1048576


def encode(c,y):
    x = np.digitize(c,BINS)
    code = solver.compress(x,K)*64 + y@(1<<np.arange(6))
    return np.bincount(code,minlength=65536).reshape(1024,64)


def decode(counts):
    x = solver.histories(5,K)
    y = (np.arange(64)[:,None] >> np.arange(6)) % 2
    a,b = np.nonzero(counts)
    return x[a],y[b],counts[a,b]


def table(counts, stake=None, plan=None, margin=0.):
    x,y,m = decode(counts)
    t,q,_ = solver.run(plan,x) if plan is not None else (None,None,None)
    ref = utility(y,t,q) if plan is not None else None
    return solver.aggregate(x,y,K,STEP,CHARGE,ref,stake,margin,weights=m)


def utility(y,t,q):
    return y[np.arange(len(y)),t]-STEP*t-CHARGE*q


def fit(dest):
    dest.mkdir(parents=True,exist_ok=False)
    trees = {}
    for seed in SEEDS:
        w = worker.training(seed)
        c,y = worker.sample(w,seed+1,FIT)
        hist = encode(c,y)
        np.savez_compressed(dest/f'fit{seed}.npz',*w,counts=hist)
        data = table(hist)
        trees[seed] = {m:solver.fit(*data,m)[1] for m in METHODS}
    (dest/'plans.json').write_text(json.dumps(trees,indent=1)+'\n')


def weights(directory,seed):
    with np.load(directory/f'fit{seed}.npz') as f:
        return [f[f'arr_{j}'] for j in range(4)]


def evaluate(dest):
    assert (dest/'plans.json').exists()
    for seed in SEEDS:
        w = weights(dest,seed)
        for cohort,offset,n,sigma in [('primary',2,TEST,worker.SIGMA),('shift',3,FIT,2.2)]:
            start = time.process_time()
            hist = encode(*worker.sample(w,seed+offset,n,sigma))
            with (dest/f'{cohort}{seed}.npz').open('xb') as fp:
                np.savez_compressed(fp,counts=hist)
            print(cohort,seed,n,time.process_time()-start,flush=True)


if __name__ == '__main__':
    {'fit':fit,'evaluate':evaluate}[sys.argv[1]](Path(sys.argv[2]))
