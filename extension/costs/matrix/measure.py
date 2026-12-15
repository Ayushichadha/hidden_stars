"""Single-process Spencer worker benchmark. Run in a fresh output directory."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np

HERE = Path(__file__).resolve().parent
SPENCER = HERE.parents[1] / 'metareasoning' / 'spencer'
sys.path.insert(0, str(SPENCER))
import trial
from test_schedules import selected, checkbatch

FIRST = 146010000
N = 2048
LIMIT = 400_000
ORDER = 146020100
W = 'W' * 8
PLANS = sorted({k * 8 for k in 'RLDTW'} | {'RRLLLLLL'} | set(selected().values()))
JOBS = [(p, ns) for p in PLANS for ns in (0, LIMIT)]
EVALUATE = trial.evaluate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Meter:
    """Wrap the existing scorer in this single-threaded process only."""
    def __init__(self, plan, limit, clock=time.process_time_ns):
        self.plan = plan
        self.limit = limit
        self.clock = clock
        self.times = []
        self.late = 0

    def __iter__(self):
        # search evaluates the starting matrix before requesting a move.
        for move in self.plan:
            now = self.clock()
            if self.limit and now - self.times[0] >= self.limit:
                return
            yield move

    def score(self, a):
        value, prod, mask = EVALUATE(a)
        self.times.append(self.clock())
        if self.limit and self.times[-1] - self.times[0] > self.limit:
            # search replaces the incumbent only on a strict improvement.
            self.late += 1
            return (-1, 0), prod, mask
        return value, prod, mask


def run(seed, plan, limit):
    meter = Meter(plan, limit)
    trial.evaluate = meter.score
    try:
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        a, trace = trial.search(seed, meter)
        elapsed_cpu = time.process_time_ns() - cpu
        elapsed = time.perf_counter_ns() - start
    finally:
        trial.evaluate = EVALUATE
    assert len(meter.times) == len(trace)
    delta = np.array(meter.times) - cpu
    times = np.zeros(9, dtype=np.int64)
    times[:len(trace)] = delta
    row = (elapsed_cpu, elapsed, len(trace), meter.late, *trace[-1])
    return a, row, times


def orders():
    rng = np.random.default_rng(ORDER)
    return np.array([rng.permutation(len(JOBS)) for _ in range(N)])


def measure(out, core):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'samples.npz').exists():
        raise FileExistsError('Use a new output directory for each run.')
    os.sched_setaffinity(0, {core})
    sources = [HERE / 'protocol.md', HERE / 'measure.py', SPENCER / 'trial.py',
               SPENCER / 'test_schedules.py']
    manifest = {
        'sha256': {p.name: digest(p) for p in sources},
        'python': platform.python_version(), 'numpy': np.__version__,
        'linux': platform.release(), 'core': core,
        'cpu': next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text()
                    .splitlines() if x.startswith('model name')),
        'cpu_quota': Path('/sys/fs/cgroup/cpu.max').read_text().strip()
                     if Path('/sys/fs/cgroup/cpu.max').exists() else None,
        'cpu_clock': vars(time.get_clock_info('process_time')),
        'wall_clock': vars(time.get_clock_info('perf_counter')),
        'jobs': JOBS, 'seed': FIRST, 'n': N, 'order_seed': ORDER,
        'warmup': [146001000, 146001031],
    }
    shape = (N, len(JOBS))
    matrices = np.empty((*shape, 10, 10), np.int8)
    rows = np.empty((*shape, 6), np.int64)
    times = np.empty((*shape, 9), np.int64)
    order = orders()
    for seed in range(146001000, 146001032):
        for job in JOBS:
            run(seed, *job)
    for i, indices in enumerate(order):
        for j in indices:
            matrices[i, j], rows[i, j], times[i, j] = run(FIRST + i, *JOBS[j])
    for j in range(len(JOBS)):
        checkbatch(matrices[:, j], rows[:, j, None, -2:])
    np.savez_compressed(out / 'samples.npz', rows=rows, times=times,
                        matrices=matrices, order=order)
    manifest['sha256']['samples.npz'] = digest(out / 'samples.npz')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def interval(values):
    blocks = values.reshape(64, -1).mean(axis=1)
    err = 1.99834 * blocks.std(ddof=1) / 8  # Student t, 63 df
    return [values.mean(), values.mean() - err, values.mean() + err]


def summarize(out):
    with np.load(out / 'samples.npz') as data:
        rows, times = data['rows'], data['times']
    records = []
    for j, (plan, limit) in enumerate(JOBS):
        k = JOBS.index((W, limit))
        cpu, wall, calls, late, score, _ = rows[:, j].T
        spent = cpu - times[:, j, 0]
        stats = [score.mean() / np.sqrt(10), cpu.mean() / 1000,
                 wall.mean() / 1000, spent.mean() / 1000,
                 np.quantile(spent, .95) / 1000, calls.mean(),
                 (calls - late - 1).mean(), late.mean(),
                 *interval((rows[:, k, 4] - score) / np.sqrt(10)),
                 *interval((rows[:, k, 0] - cpu) / 1000)]
        records.append([plan, limit // 1000, *[f'{x:.6f}' for x in stats]])
    with (out / 'summary.csv').open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow('plan deadline_us score cpu_us wall_us post_init_cpu_us '
                        'p95_post_init_cpu_us calls timely_moves late_rate '
                        'W_minus_plan_score score_lo score_hi W_minus_plan_cpu_us '
                        'cpu_lo cpu_hi'.split())
        writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--core', type=int, default=2)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        measure(args.output, args.core)
    summarize(args.output)
