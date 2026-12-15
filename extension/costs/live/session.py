"""One-process-per-command interface for the ASTRA feedback experiment."""
from pathlib import Path
import json
import os
import random
import re
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'metareasoning' / 'spencer'))
from trial import search

LOGS = Path(os.environ.get('ASTRA_LOGS', HERE / 'sessions'))
CODES = 'ABCDE'
MOVES = 'RLDTW'
N_DEV = 64
N_TEST = 256
BUDGET = 4


def allocation():
    rng = random.Random(241731)
    jobs = {}
    for block in range(10):
        key = ''.join(rng.sample(MOVES, 5))
        cells = [(known, feedback) for known in (True, False)
                 for feedback in (True, False)]
        rng.shuffle(cells)
        for known, feedback in cells:
            jobs[f'S{len(jobs)+1:02}'] = dict(block=block, key=key, known=known,
                                               feedback=feedback)
    return jobs


def instructions(job):
    mapping = ('Mapping ' + ' '.join(f'{x}={y}' for x, y in zip(CODES, job['key']))
               if job['known'] else 'Mapping hidden. Each letter corresponds to one different move.')
    mode = ('After each proposal you see its mean score and mean minimizer count.'
            if job['feedback'] else 'All trial outcomes are masked until the study ends.')
    return f"""Design four distinct eight-letter programs using A,B,C,D,E. Submit one at a time. Your best by mean score on 64 fixed development starts (then fewest mean minimizers, then earliest) is automatically kept for fresh starts.
Each program starts from a random 10 by 10 sign matrix. Each letter proposes a change. Keep strict improvements in score, breaking ties by fewer minimizing sign vectors up to sign. Maximize discrepancy, the minimum over sign vectors x of max absolute entry of Ax divided by sqrt(10).
Move types in no particular order
R restart at random
L flip one random entry
D flip one random entry in each of two different rows
T choose a minimizing sign vector and one of its largest absolute rows at random and flip an entry to increase this row magnitude by two
W all minimizing vectors and their largest absolute rows vote for flips increasing those magnitudes by two, take a highest vote entry with random tie break
T and W fall back to L if needed.
{mapping}
{mode}
Use the same command with a single eight-letter program appended for each submission. Stop after four."""


def decode(job, program):
    return program.translate(str.maketrans(CODES, job['key']))


def seeds(block, test=False):
    base = (118000000 if test else 117000000) + 1000 * block
    return range(base, base + (N_TEST if test else N_DEV))


def develop(block, plan):
    v = np.array([search(s, plan)[1][-1] for s in seeds(block)])
    return dict(total=int(v[:, 0].sum()), multiplicity=int(-v[:, 1].sum()))


def winner(rows):
    return max(rows, key=lambda r: (r['total'], -r['multiplicity']))


def reply(job, row, count):
    msg = f'Accepted {count}/{BUDGET}.'
    if job['feedback']:
        msg += (f" Score {row['total']/N_DEV/np.sqrt(10):.6f},"
                f" minimizers {row['multiplicity']/N_DEV:.4f}.")
    return msg


def main(sid, program=None):
    job = allocation()[sid]
    LOGS.mkdir(exist_ok=True, parents=True)
    path = LOGS / f'{sid}.json'
    if program is None:
        msg = instructions(job)
        data = dict(start_ns=time.monotonic_ns(), rows=[])
        with path.open('x') as f:
            json.dump(data, f)
    else:
        data = json.loads(path.read_text())
        rows = data['rows']
        if (len(rows) >= BUDGET or not re.fullmatch('[A-E]{8}', program)
                or any(r['program'] == program for r in rows)):
            raise ValueError('Submit a new program of eight letters A through E within budget.')
        plan = decode(job, program)
        start = time.monotonic_ns()
        cpu = time.process_time_ns()
        result = develop(job['block'], plan)
        cpu = time.process_time_ns() - cpu
        end = time.monotonic_ns()
        rows.append(dict(program=program, **result, cpu_ns=cpu, start_ns=start, end_ns=end))
        msg = reply(job, rows[-1], len(rows))
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(data, indent=2) + '\n')
        temp.replace(path)
    print(msg)


if __name__ == '__main__':
    main(*sys.argv[1:])
