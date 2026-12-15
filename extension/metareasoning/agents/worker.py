"""Budgeted broad-to-local switches. Run with Python 3.12, NumPy 2.3."""
from itertools import combinations, product
from pathlib import Path
import gzip, json, random
import numpy as np

ROOT = Path(__file__).parent
TASKS = {'cap5': (3, 5), 'cycle7': (7, 3)}
SPLITS = {'train': (0, 256), 'tune': (1000, 128), 'test': (2000, 512)}
WIDTH = 4


def tables(task):
    m, n = TASKS[task]
    points = list(product(range(m), repeat=n))
    bits = [1 << i for i in range(len(points))]
    index = dict(zip(points, bits))
    if task == 'cap5':
        blocks = [[index[tuple((-a-b)%3 for a,b in zip(p,q))] for p in points] for q in points]
    else:
        offsets = list(product((-1,0,1), repeat=n))
        blocks = [sum(index[tuple((a+b)%7 for a,b in zip(p,d))] for d in offsets) for p in points]
    return bits, blocks


def refill(task, tables, order, keep=()):
    bits, blocks = tables
    chosen, mask = [], 0
    for i in (*keep, *order):
        if mask & bits[i]:
            continue
        if task == 'cap5':
            row = blocks[i]
            mask |= bits[i]
            for j in chosen:
                mask |= row[j]
        else:
            mask |= blocks[i]
        chosen.append(i)
    return chosen


def verify(task, ids):
    """Separate integer checker, using neither bit masks nor precomputed points."""
    m, n = TASKS[task]
    if len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < m**n for i in ids):
        raise ValueError("Invalid vertices")
    s = {tuple((i//m**k) % m for k in range(n)) for i in ids}
    for a,b in combinations(s, 2):
        if task == 'cap5':
            conflict = tuple((2*x-y)%3 for x,y in zip(a,b)) in s
        else:
            conflict = all(abs(x-y) in (0,1,6) for x,y in zip(a,b))
        if conflict:
            raise ValueError("Forbidden configuration")
    return len(s)


def simulate(task, tab, seed):
    rng = random.Random(seed)
    ids = list(range(len(tab[0])))
    orders = [rng.sample(ids,len(ids)) for _ in range(1+5*WIDTH)]
    initial = refill(task, tab, orders[0])
    schedules, x, restart_sizes = [], [], []
    for clock in range(6):
        best, age, previous, gains = initial, 0, len(initial), []
        for t in range(5):
            if clock == 5:
                x.append([len(initial), len(best), previous, age, sum(gains[-WIDTH:])])
            for j in range(WIDTH):
                order = orders[1+t*WIDTH+j]
                keep = ()
                if t >= clock:
                    support = set(best)
                    keep = [v for v in order if v in support][4:]
                candidate = refill(task, tab, order, keep)
                previous = len(candidate)
                if clock == 5:
                    restart_sizes.append(previous)
                gains.append(max(0, previous-len(best)))
                age += 1
                if previous > len(best):
                    best, age = candidate, 0
        schedules.append(sorted(best))
    return dict(seed=seed, prefix=x, restarts=restart_sizes, solutions=schedules)


def fit(x, y, alpha):
    """Backward regression of switch-now minus rollout of the fitted later policy."""
    future = y[:, 5].copy()
    models = []
    for t in reversed(range(5)):
        a = x[:, t]
        mu, sd = a.mean(0), a.std(0)
        sd[sd == 0] = 1.
        z = (a-mu)/sd
        d = y[:, t]-future
        w = np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]), z.T@(d-d.mean()))
        models.insert(0, (mu, sd, w, d.mean()))
        future = np.where(z@w+d.mean() > 0, y[:, t], future)
    return models


def policy(x, kind, h):
    if kind == 'fixed':
        return np.full(len(x),h,dtype=int)
    result = np.full(len(x),5)
    for t in range(5):
        if kind == 'reactive':
            switch = x[:,t,1] >= h
        elif kind == 'learned':
            mu,sd,w,intercept = h[t]
            switch = ((x[:,t]-mu)/sd)@w+intercept > 0
        else:
            raise ValueError("Policy unknown")
        result[(result==5)&switch] = t
    return result


def take(y,c):
    return y[np.arange(len(y)),c]


def evaluate(task, data):
    x,y = {},{}
    for split, rows in data.items():
        x[split] = np.array([r['prefix'] for r in rows],float)
        y[split] = np.array([[verify(task,s) for s in r['solutions']] for r in rows])
    params = {'fixed': list(range(6)),
              'reactive': list(range(int(x['train'][:,:,1].min()),int(x['train'][:,:,1].max())+2)),
              'learned': [1,10,100,1000]}
    choices, tuning = {},{}
    for kind, grid in params.items():
        models = [fit(x['train'],y['train'],a) for a in grid] if kind=='learned' else grid
        means = [float(take(y['tune'],policy(x['tune'],kind,m)).mean()) for m in models]
        k = int(np.argmax(means))
        choices[kind] = policy(x['test'],kind,models[k])
        tuning[kind] = dict(params=grid,means=means,selected=grid[k])
    yt = y['test']
    choices['oracle'] = yt.argmax(1)
    choices['hindsight_fixed'] = np.full(len(yt),yt.mean(0).argmax())
    baseline = take(yt,choices['fixed'])
    draws = np.random.default_rng(2727).integers(len(yt),size=(10000,len(yt)))
    stats = {}
    for kind, c in choices.items():
        scores = take(yt,c)
        d = scores-baseline
        mix = yt.mean(0)[c].mean()-baseline.mean()
        stats[kind] = dict(mean=float(scores.mean()), gain=float(d.mean()),
                           ci=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                           wins=int(sum(d>0)), losses=int(sum(d<0)),
                           counts=np.bincount(c,minlength=6).tolist(),
                           mix=float(mix), matching=float(d.mean()-mix))
    for i, row in enumerate(data['test']):
        row['choices'] = {k:int(v[i]) for k,v in choices.items()}
    return dict(tuning=tuning, clocks=yt.mean(0).tolist(), test=stats)


def main():
    summary = {}
    for k, task in enumerate(TASKS):
        tab = tables(task)
        data = {s:[simulate(task,tab,27000000+k*10000+offset+i) for i in range(n)]
                for s,(offset,n) in SPLITS.items()}
        summary[task] = evaluate(task,data)
        print(task,summary[task],flush=True)
        with (ROOT/(task+'.json.gz')).open('wb') as f:
            f.write(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()
