"""A matched 32-evaluation race. Only requested outcomes are exposed to each design."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import combinations, product
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'allocation'))
import collect as lab

FIXED = [''.join(p) for p in product('PF',repeat=3)]
METHODS = FIXED+['adaptive','uniform_P','uniform_F']
REPS = 16
HOLDOUT = 16


def jobs():
    return [(i,age,790000000+j*10000)
            for j,(i,age,_) in enumerate(product(lab.loop.TASKS,lab.AGES,range(REPS)))]


def covariance(active, shared):
    pairs = []
    for a,b in combinations(active,2):
        x,y = np.asarray(shared[a]),np.asarray(shared[b])
        pairs.append((x-x.mean())@(y-y.mean())/(len(x)-1))
    return float(np.mean(pairs))


def choose(method,ask):
    active = list(lab.ANCHORS)
    shared = {p:[] for p in active}
    values = {p:[] for p in active}
    rounds = (4,) if method.startswith('uniform') else (2,2,4)
    logs = []
    for j, count in enumerate(rounds):
        cov = None
        if method == 'adaptive' and j:
            cov = covariance(active,shared)
            design = 'P' if cov >= 0 else 'F'
        elif method == 'adaptive':
            design = 'P'
        elif method.startswith('uniform'):
            design = method[-1]
        else:
            design = method[j]
        ids = []
        for _ in range(count):
            for p in active:
                off = len(values[p]) + (0 if design=='P' else 32*p)
                gain = ask(p,off)
                ids.append([p,off])
                if design=='P':
                    shared[p].append(gain)
                values[p].append(gain)
        active.sort(key=lambda p:(-sum(values[p])/len(values[p]),p))
        logs.append(dict(order=active.copy(),arm=design,cov=cov,ids=ids))
        active = active[:len(active)//2]
    return int(active[0]), logs


def collect(job):
    t0 = time.process_time()
    i,age,seed = job
    cases, gains = {}, {}
    def ask(p,off):
        if off not in cases:
            cases[off] = lab.start(i,seed+off,age)
        if (p,off) not in gains:
            case = cases[off]
            gains[p,off] = float(lab.path(i,case,p)-case[1])
        return gains[p,off]

    methods = {key:choose(key,ask) for key in METHODS}
    return dict(task=i,age=age,seed=seed,methods=methods,
                gains=[[p,o,g] for (p,o),g in gains.items()],cpu=time.process_time()-t0)


def holdout(job):
    i,age,seed = job
    rows = []
    for j in range(HOLDOUT):
        case = lab.start(i,seed+1024+j,age)
        rows.append(lab.full(i,case)-case[1])
    return np.array(rows)


def run(dest, stage):
    with ProcessPoolExecutor(max_workers=3) as pool:
        if stage=='collect':
            dest.mkdir(exist_ok=False)
            with gzip.open(dest/'runs.jsonl.gz','xt') as out:
                for j,row in enumerate(pool.map(collect,jobs()),1):
                    out.write(json.dumps(row,separators=(',',':'))+'\n')
                    if j%64==0:
                        print(j, flush=True)
        elif stage=='holdout':
            import hashlib
            digest = hashlib.sha256((dest/'runs.jsonl.gz').read_bytes()).hexdigest()
            assert digest == (dest/'sealed.sha256').read_text().split()[0]
            rows = list(pool.map(holdout,jobs()))
            with (dest/'holdout.npz').open('xb') as out:
                np.savez_compressed(out,scores=np.array(rows))
        else:
            raise ValueError(stage)


if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2])
