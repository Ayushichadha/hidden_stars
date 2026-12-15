"""An early-exit rule using only the incumbent discrepancy."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import platform

import measure as m
import numpy as np

JOBS = [(p * 8, stop) for p in 'WT' for stop in (False, True)]
FIRST = 146100000
N = 4096
ORDER = 146110000


class Stop:
    def __init__(self, plan):
        self.plan = plan
        self.done = False

    def score(self, matrix):
        result = m.EVALUATE(matrix)
        if result[0][0] >= 4:
            self.done = True
        return result

    def __iter__(self):
        for move in self.plan:
            if self.done:
                return
            yield move


def run(seed, plan, early):
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    if early:
        policy = Stop(plan)
        m.trial.evaluate = policy.score
        try:
            matrix, trace = m.trial.search(seed, policy)
        finally:
            m.trial.evaluate = m.EVALUATE
    else:
        matrix, trace = m.trial.search(seed, plan)
    cpu = time.process_time_ns() - cpu
    wall = time.perf_counter_ns() - wall
    return matrix, (cpu, wall, len(trace), *trace[-1]), trace[:, 0]


def orders():
    rng = np.random.default_rng(ORDER)
    return np.array([rng.permutation(4) for _ in range(N)])


def collect(out, core):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'stop.npz').exists():
        raise FileExistsError('Use a new output directory.')
    os.sched_setaffinity(0, {core})
    sources = [m.HERE / p for p in ('stop.py', 'measure.py', 'stop_protocol.md')]
    sources.append(m.SPENCER / 'trial.py')
    metadata = dict(core=core, seed=FIRST, n=N, jobs=JOBS, order_seed=ORDER,
                    python=platform.python_version(), numpy=np.__version__,
                    cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo')
                             .read_text().splitlines() if x.startswith('model name')),
                    sha256={p.name: m.digest(p) for p in sources})
    order = orders()
    matrices = np.empty((N, 4, 10, 10), np.int8)
    rows = np.empty((N, 4, 5), np.int64)
    scores = np.zeros((N, 4, 9), np.int8)
    for seed in range(146090000, 146090032):
        for job in JOBS:
            run(seed, *job)
    for i, indices in enumerate(order):
        for j in indices:
            matrices[i, j], rows[i, j], trace = run(FIRST + i, *JOBS[j])
            scores[i, j, :len(trace)] = trace
    for j in range(4):
        m.checkbatch(matrices[:, j], rows[:, j, None, -2:])
    np.savez_compressed(out / 'stop.npz', order=order, matrices=matrices,
                        rows=rows, scores=scores)
    metadata['sha256']['stop.npz'] = m.digest(out / 'stop.npz')
    (out / 'stop_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')


def summarize(out):
    data = np.load(out / 'stop.npz')['rows']
    with (out / 'stop.csv').open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow('plan full_score early_score full_calls early_calls full_cpu_us '
                        'early_cpu_us saved_us saved_lo saved_hi losses worse_tiebreak '
                        'full_wall_us early_wall_us'.split())
        for j in [0, 2]:
            a, b = data[:, j], data[:, j+1]
            saved = (a[:, 0] - b[:, 0]) / 1000
            worse = (b[:, 3] == a[:, 3]) & (b[:, 4] < a[:, 4])
            stats = [a[:, 3].mean() / np.sqrt(10), b[:, 3].mean() / np.sqrt(10),
                     a[:, 2].mean(), b[:, 2].mean(),
                     a[:, 0].mean()/1000, b[:, 0].mean()/1000,
                     *m.interval(saved), (b[:, 3] < a[:, 3]).sum(), worse.sum(),
                     a[:, 1].mean()/1000, b[:, 1].mean()/1000]
            writer.writerow([JOBS[j][0], *[f'{x:.6f}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--core', type=int, default=2)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        collect(args.output, args.core)
    summarize(args.output)
