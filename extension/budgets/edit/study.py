"""Run exactly 48 evaluations, with an optional independent check of finalists."""
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'live'))
import lab

EDIT = ('incumbent', 'last', 'random')
DESIGN = ('common', 'fresh', 'confirm')


def propose(rows, method, block):
    rng = random.Random(80000 + block*10 + len(rows))
    parent = None
    if len(rows) >= 2 and method != 'random':
        parent = int(np.argmax([r['gain'] for r in rows])) if method=='incumbent' else len(rows)-1
    while True:
        if parent is None:
            p = ''.join(rng.choices('ABCDE', k=6))
        else:
            letters = list(rows[parent]['p'])
            for pos in rng.sample(range(6), 2):
                letters[pos] = rng.choice('ABCDE'.replace(letters[pos],''))
            p = ''.join(letters)
        if all(r['p'] != p for r in rows):
            return p, parent


def trial(block, method, design):
    wall = time.monotonic_ns()
    cpu = time.process_time_ns()
    job = dict(block=block, shared=design!='fresh', prepared=bool(block%2))
    n = 6 if design=='confirm' else 8
    rows = []
    for t in range(6):
        p, parent = propose(rows, method, block)
        a, b, _ = lab.run(p, job, t, n=n)
        rows.append(dict(p=p, parent=parent, gain=float(np.mean(b-a))))
    top = sorted(range(6), key=lambda i: -rows[i]['gain'])[:2]
    choices = {design:top[0]}
    if design=='confirm':
        for i in top:
            a, b, _ = lab.run(rows[i]['p'], job, phase=1, n=n)
            rows[i]['check'] = float(np.mean(b-a))
        choices['confirm'] = max(sorted(top), key=lambda i: rows[i]['check'])
        choices['pooled'] = max(sorted(top), key=lambda i: rows[i]['check']+rows[i]['gain'])
    return dict(block=block, method=method, design=design, rows=rows, choices=choices,
                cpu_ns=time.process_time_ns()-cpu, wall_ns=time.monotonic_ns()-wall)


def search():
    rng = random.Random(4500)
    for b in range(496,500):
        trial(b,'incumbent','confirm')
    with (ROOT/'logs.jsonl').open('x') as f:
        for b in range(500,692):
            jobs = [(m,d) for m in EDIT for d in DESIGN]
            rng.shuffle(jobs)
            for m,d in jobs:
                f.write(json.dumps(trial(b,m,d), separators=(',',':'))+'\n')


def test():
    logs = [json.loads(r) for r in (ROOT/'logs.jsonl').read_text().splitlines()]
    assert len(logs)==192*9
    cache = {}
    for r in logs:
        b = r['block']
        job = dict(block=b, prepared=bool(b%2), shared=True)
        for idx in r['choices'].values():
            p = r['rows'][idx]['p']
            if (b,p) not in cache:
                _, v, _ = lab.run(p, job, phase=2, n=128)
                cache[b,p] = float(v.mean())
    with (ROOT/'heldout.csv').open('x') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['block','program','score'])
        for (b,p), v in sorted(cache.items()):
            w.writerow([b,p,v])


if __name__ == '__main__':
    {'search':search, 'test':test}[sys.argv[1]]()
