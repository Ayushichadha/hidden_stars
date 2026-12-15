"""Fresh, interleaved, independent CPU measurements for all fixed prefixes."""
import argparse
import json
import os
import platform
from pathlib import Path

import measure as m
import stop
import numpy as np

JOBS = [(p, i) for p in 'WT' for i in range(1, 10)] + [('W', 0), ('T', 0)]
FIRST = 146200000
N = 2048
ORDER = 146210000
WARM = 146190000


def run(seed, job):
    tactic, calls = job
    return stop.run(seed, tactic * ((calls or 9)-1), calls == 0)


def orders():
    rng = np.random.default_rng(ORDER)
    return np.array([rng.permutation(len(JOBS)) for _ in range(N)])


def collect(out, core):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'cpu.npz').exists():
        raise FileExistsError('Use a new output directory.')
    os.sched_setaffinity(0, {core})
    sources = [m.HERE / p for p in ('cpu_collect.py', 'measure.py', 'cpu_protocol.md', 'stop.py')]
    sources.append(m.SPENCER / 'trial.py')
    metadata = dict(core=core, seed=FIRST, n=N, jobs=JOBS, order_seed=ORDER,
                    python=platform.python_version(), numpy=np.__version__,
                    warmup=[WARM, WARM+31], linux=platform.release(),
                    cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo')
                             .read_text().splitlines() if x.startswith('model name')),
                    sha256={p.name: m.digest(p) for p in sources})
    order = orders()
    matrices = np.empty((N, len(JOBS), 10, 10), np.int8)
    rows = np.empty((N, len(JOBS), 5), np.int64)
    scores = np.zeros((N, len(JOBS), 9), np.int8)
    for seed in range(WARM, WARM+32):
        for job in JOBS:
            run(seed, job)
    for i, indices in enumerate(order):
        for j in indices:
            matrices[i, j], rows[i, j], trace = run(FIRST + i, JOBS[j])
            scores[i, j, :len(trace)] = trace
    for j in range(len(JOBS)):
        m.checkbatch(matrices[:, j], rows[:, j, None, -2:])
    np.savez_compressed(out / 'cpu.npz', order=order, matrices=matrices,
                        rows=rows, scores=scores)
    metadata['sha256']['cpu.npz'] = m.digest(out / 'cpu.npz')
    (out / 'cpu_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--core', type=int, default=2)
    args = parser.parse_args()
    collect(args.output, args.core)
