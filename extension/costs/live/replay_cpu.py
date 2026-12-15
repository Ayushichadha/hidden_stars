"""Post hoc control for CPU overhead from the short-lived session processes."""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import session as s
from analysis import recorded, interval

REPEATS = 4


def collect(jobs, core, path):
    if path.exists():
        raise FileExistsError('Choose a fresh output path.')
    os.sched_setaffinity(0, {core})
    assert len(os.listdir('/proc/self/task')) == 1, 'Set thread limits before launching Python'
    schedule = {}
    for job in jobs:
        sid = job['sid']
        schedule[sid] = json.loads((s.HERE / 'sessions' / (sid+'.json')).read_text())['rows']
    for move in s.MOVES:
        s.develop(20, move*8)
    rng = random.Random(8813)
    log = []
    for repeat in range(REPEATS):
        for job in rng.sample(jobs, len(jobs)):
            sid = job['sid']
            for i, row in enumerate(schedule[sid]):
                plan = s.decode(job, row['program'])
                start = time.process_time_ns()
                actual = s.develop(job['block'], plan)
                elapsed = time.process_time_ns() - start
                assert all(actual[k] == row[k] for k in actual)
                log.append([repeat, sid, i, elapsed])
    path.write_text(json.dumps(dict(cpu=core, python=platform.python_version(),
                                    numpy=np.__version__, rows=log), indent=None)+'\n')


def summary(jobs, path):
    log = json.loads(path.read_text())['rows']
    keys = {(r, sid, step) for r in range(REPEATS) for sid in s.allocation()
            for step in range(s.BUDGET)}
    assert len(keys) == len(log) and keys == {tuple(r[:3]) for r in log}
    costs = {j['sid']: sum(t for _, sid, _, t in log if sid == j['sid'])/REPEATS/1e6
             for j in jobs}
    def means(visible):
        return np.array([np.mean([costs[j['sid']] for j in jobs
                                  if j['block'] == b and j['feedback'] == visible])
                         for b in range(10)])
    return dict(visible_ms=means(True).mean(), masked_ms=means(False).mean(),
                difference_ms=interval(means(True)-means(False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect-core', type=int)
    parser.add_argument('path', type=Path, nargs='?', default=s.HERE / 'replay_cpu.json')
    args = parser.parse_args()
    jobs = recorded(False)
    if args.collect_core is not None:
        collect(jobs, args.collect_core, args.path)
    print(json.dumps(summary(jobs, args.path), indent=2))
