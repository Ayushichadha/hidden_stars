"""A deterministic, vectorized 12-circle laboratory with an append-only CLI."""
from pathlib import Path
import json
import random
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SCALES = dict(zip('ABCDE', (.005, .015, .05, .15, .35)))
ROUNDS = 6
BLOCKS = 24


def design():
    rng = random.Random(410219)
    jobs = {}
    for b in range(BLOCKS):
        first = bool(rng.getrandbits(1))
        for shared in (first, not first):
            jobs[f'R{len(jobs)+1:02}'] = dict(block=b, shared=shared, prepared=bool(b % 2))
    return jobs


def instructions(job):
    start = ('Each initial layout has previously had 48 accepted-or-rejected moves at scale .10.'
             if job['prepared'] else 'Initial centers are independent uniform in [.04,.96] squared.')
    cases = ('Each trial uses the same eight starts and random moves, paired across all programs.'
             if job['shared'] else 'Each trial uses eight fresh starts and independent random moves.')
    return f"""You are designing a reusable optimizer for 12 circles in a unit square.
Write SIX DISTINCT programs, one per command. Each is a string of six letters from ABCDE.
The letter gives the Gaussian standard deviation for a stage of four moves.
A=.005 B=.015 C=.05 D=.15 E=.35. Each move picks one random center,
adds independent Gaussian offsets to x and y and clips coordinates inside the square.
Each radius is the smaller of its distance to the boundary and half its nearest-center distance.
Keep a move only if it increases the sum of radii.
{start}
{cases}
Maximize mean improvement in the sum of radii. The trial with the largest observed mean gain
(earliest if tied) is deployed on unseen starts from the same distribution.
Adapt after each trial. Append one six-letter program to this same command each time.
After six trials stop. Do not write code or inspect other files."""


def seed(job, step, phase=0):
    # Phase 0 is live, 1 is the shadow selector, 2 is the final test.
    return 625000000 + 1000*job['block'] + 100*phase + (0 if job['shared'] else step)


def score(x):
    dif = x[:, :, None] - x[:, None, :]
    d2 = np.einsum('bijk,bijk->bij', dif, dif)
    d2[:, np.arange(12), np.arange(12)] = np.inf
    radius = np.minimum(np.minimum(x, 1-x).min(2), .5*np.sqrt(d2.min(2)))
    return radius.sum(1)*(1-1e-12)


def run(program, job, step=0, phase=0, n=8):
    rng = np.random.default_rng(seed(job, step, phase))
    x = rng.uniform(.04, .96, (n, 12, 2))
    v = score(x)
    scales = ([.10]*48 if job['prepared'] else []) + [SCALES[p] for p in program for _ in range(4)]
    indices = rng.integers(12, size=(len(scales), n))
    noise = rng.normal(size=(len(scales), n, 2))
    ii = np.arange(n)
    for t, (idx, eps, sd) in enumerate(zip(indices, noise, scales)):
        if t == len(scales)-24:
            initial = v.copy()
        y = x.copy()
        y[ii, idx] = (x[ii, idx] + sd*eps).clip(.001, .999)
        w = score(y)
        keep = w > v
        x[keep], v[keep] = y[keep], w[keep]
    return initial, v, x


def measure(program, job, step, phase=0):
    start = time.monotonic_ns()
    cpu = time.process_time_ns()
    a, b, _ = run(program, job, step, phase)
    gain = float(np.mean(b-a))
    return dict(program=program, gain=gain, cpu_ns=time.process_time_ns()-cpu,
                start_ns=start, end_ns=time.monotonic_ns())


def memory(rows):
    return 'Mean gains so far\n' + '\n'.join(
        f"{i} {r['program']} {r['gain']:.9f}" for i, r in enumerate(rows, 1))


def main(sid, program=None):
    job = design()[sid]
    folder = ROOT / 'sessions'
    folder.mkdir(exist_ok=True)
    path = folder / (sid + '.json')
    if not program:
        message = instructions(job)
        with path.open('x') as f:
            json.dump(dict(opened_ns=time.monotonic_ns(), trials=[]), f)
    else:
        data = json.loads(path.read_text())
        rows = data['trials']
        if (len(rows) >= ROUNDS or not re.fullmatch('[ABCDE]{6}', program)
                or any(program == row['program'] for row in rows)):
            raise ValueError('Submit a new program of six letters A through E within budget.')
        rows.append(measure(program, job, len(rows)))
        message = memory(rows)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(data, indent=2)+'\n')
        temp.replace(path)
    print(message)


if __name__ == '__main__':
    main(*sys.argv[1:])
