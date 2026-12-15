"""Campaigns with online dispatch of actual worker paths and delayed evaluation."""
import gzip
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import process_time_ns as cpu, perf_counter_ns as wall

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "autoresearch"))
import loop

AGES = (0, 30, 120, 480)
REPS = 12
ANCHORS = (0, 1, 3, 5, 10, 12, 14, 15)
SPECIALISTS = (0, 3, 7, 15)
POLICIES = ('race', 'fixed8', 'sweep', 'fixed4', 'greedy', 'ucb')
ARMS = ('paired', 'independent')
TRIALS = 32
TEST = 16


def design():
    jobs = []
    for i in loop.TASKS:
        for age in AGES:
            for k in range(REPS):
                jobs.append((i, age, 510000000 + 10000 * len(jobs)))
    return jobs


def start(i, seed, age):
    rng = np.random.default_rng(seed)
    shape = loop.SHAPE[i]
    x = loop.init(i, rng)
    v = loop.score(i, x)
    lo = 4 if i == 41 else 0
    for _ in range(age):
        j = rng.integers(lo, shape[0])
        y = loop.proposal(i, x, j, rng.normal(size=shape[1:]), False)
        u = loop.score(i, y)
        if u > v:
            x, v = y, u
    idx = rng.integers(lo, shape[0], (4, 6))
    noise = rng.normal(size=(4, 6) + shape[1:])
    return x, v, idx, noise


def path(i, case, program):
    x, _, idx, noise = case
    v = loop.score(i, x)
    for t in range(4):
        fine = (program >> (3 - t)) & 1
        for j, z in zip(idx[t], noise[t]):
            y = loop.proposal(i, x, j, z, fine)
            u = loop.score(i, y)
            if u > v:
                x, v = y, u
    return v


def full(i, case):
    x, v, idx, noise = case
    rows = [(x, v)]
    for t in range(4):
        children = []
        for state, score in rows:
            for fine in (0, 1):
                x, v = state, score
                for j, z in zip(idx[t], noise[t]):
                    y = loop.proposal(i, x, j, z, fine)
                    u = loop.score(i, y)
                    if u > v:
                        x, v = y, u
                children.append((x, v))
        rows = children
    return np.array([v for _, v in rows])


def fit(i):
    data = [np.load(loop.ROOT / 'data' / f'{i}_{s}fit.npz')['u'] for s in ('', 'warm_')]
    initial = np.array([u[:, 1].mean() for u in data])
    means = np.stack([(u[:, 16:] - u[:, 1, None]).mean(0) for u in data])
    return initial, means


def controller(policy, ask):
    total = np.zeros(16)
    n = np.zeros(16, int)

    def observe(p):
        total[p] += ask(p, int(n[p]))
        n[p] += 1

    def rank(active):
        return sorted(active, key=lambda p: (-total[p]/n[p], p))

    active = list(ANCHORS)
    if policy == 'race':
        for reps in (2, 2, 4):
            for _ in range(reps):
                for p in active:
                    observe(p)
            active = rank(active)[:len(active)//2]
    elif policy in ('greedy', 'ucb'):
        for p in active:
            observe(p)
        scale = np.std(total[active]) if policy == 'ucb' else 0
        for t in range(9, 33):
            bonus = scale * np.sqrt(2*np.log(t)/n[active])
            observe(active[np.argmax(total[active]/n[active] + bonus)])
    else:
        active = {'fixed4': SPECIALISTS, 'fixed8': ANCHORS, 'sweep': range(16)}[policy]
        for _ in range(TRIALS // len(active)):
            for p in active:
                observe(p)
    chosen = rank(active)[0]
    return chosen, total[chosen] / n[chosen]


def run(i, age, base):
    starts = {}
    jobs = [(a, p) for a in ARMS for p in POLICIES]
    random.Random(base).shuffle(jobs)
    prep_ns = 0
    prep_wall = 0
    logs = []
    for arm, policy in jobs:
        trials = []
        worker_ns = 0
        worker_wall = 0
        t0 = cpu()
        tw = wall()
        before = prep_ns
        before_wall = prep_wall

        def ask(plan, count):
            nonlocal prep_ns, worker_ns, prep_wall, worker_wall
            off = count + (32*plan if arm == 'independent' else 0)
            if off not in starts:
                t = cpu()
                w = wall()
                starts[off] = start(i, base+off, age)
                prep_ns += cpu()-t
                prep_wall += wall()-w
            case = starts[off]
            t = cpu()
            w = wall()
            value = path(i, case, plan)
            worker_ns += cpu()-t
            worker_wall += wall()-w
            trials.append((plan, off, float(value)))
            return value - case[1]

        chosen, reward = controller(policy, ask)
        gross = cpu()-t0-(prep_ns-before)
        elapsed = wall()-tw-(prep_wall-before_wall)
        logs.append(dict(arm=arm, policy=policy, chosen=chosen, mean=reward,
                         trials=trials, path_ns=worker_ns, path_wall_ns=worker_wall,
                         total_ns=gross, total_wall_ns=elapsed))

    mu, means = fit(i)
    refs = dict(archive=int(means.mean(0).argmax()),
                first=int(means[np.argmin(abs(starts[0][1]-mu))].argmax()))
    return dict(task=i, age=age, base=base, refs=refs, logs=logs,
                roots={k: float(v[1]) for k, v in starts.items()},
                prep_ns=prep_ns, prep_wall_ns=prep_wall)


def main(where, core):
    where.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {core})
    t = cpu()
    w = wall()
    with gzip.open(where/'campaigns.jsonl.gz', 'xt') as f:
        for j, job in enumerate(design()):
            f.write(json.dumps(run(*job), separators=(',', ':'))+'\n')
            if j % 48 == 47:
                print('development', j+1, (cpu()-t)/1e9, flush=True)
    manifest = dict(cpu_core=core, python=platform.python_version(), numpy=np.__version__,
                    cpu_model=next(r.split(':')[1].strip() for r in Path('/proc/cpuinfo')
                                   .read_text().splitlines() if r.startswith('model name')),
                    host=platform.system(), dev_wall_ns=wall()-w, dev_cpu_ns=cpu()-t)
    (where/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]))
