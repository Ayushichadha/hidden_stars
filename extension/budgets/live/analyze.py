"""Reconstruct visible histories. Evaluate once all lists have been sealed."""
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import sys

import numpy as np
import lab

ROOT = lab.ROOT


def verify(stamp):
    for line in (ROOT / stamp).read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def lists(replay=False):
    verify('plan.sha256')
    verify('sealed.sha256')
    jobs = lab.design()
    assert json.loads((ROOT/'jobs.json').read_text()) == jobs
    for sid, job in jobs.items():
        data = json.loads((ROOT/'sessions'/(sid+'.json')).read_text())
        rows = data['trials']
        assert len(rows) == len(set(r['program'] for r in rows)) == lab.ROUNDS
        tick = data['opened_ns']
        for i, r in enumerate(rows):
            p = r['program']
            assert len(p) == 6 and set(p) <= set(lab.SCALES)
            assert tick < r['start_ns'] < r['end_ns'] and r['cpu_ns'] > 0
            tick = r['end_ns']
            if replay:
                assert abs(lab.measure(p, job, i)['gain']-r['gain']) < 1e-13
        yield sid, job, rows, (tick-data['opened_ns'])/1e9
    for block in range(lab.BLOCKS):
        choices = random.Random(56780+block).sample(range(5**6), 6)
        for name, plans in [
                ('sweep', [x*6 for x in 'ABCDE']+['EDCBAA']),
                ('random', [''.join('ABCDE'[j//5**i % 5] for i in range(6)) for j in choices])]:
            for shared in (False, True):
                job = dict(block=block, shared=shared, prepared=bool(block % 2))
                rows = [dict(program=p, gain=lab.measure(p, job, i)['gain']) for i,p in enumerate(plans)]
                yield name, job, rows, 0.0


def independent_check(x, v):
    # Scalar recomputation from boundary and pair distances on all held-out layouts.
    for layout, score in zip(x.tolist(), v):
        radii = [min(a, b, 1-a, 1-b) for a,b in layout]
        for i in range(12):
            for j in range(i):
                h = math.dist(layout[i], layout[j])/2
                radii[i] = min(radii[i], h)
                radii[j] = min(radii[j], h)
        assert min(radii) >= 0 and abs(sum(radii)*(1-1e-12)-score) < 1e-12


def evaluate(sid, job, rows, elapsed):
    programs = [r['program'] for r in rows]
    gains = [r['gain'] for r in rows]
    test = []
    for p in programs:
        initial, final, x = lab.run(p, dict(job, shared=True), phase=2, n=256)
        independent_check(x, final)
        test.append(float(final.mean()))
    i = int(np.argmax(gains))
    shadow = {}
    for shared in (False, True):
        dev = [lab.measure(p, dict(job, shared=shared), k, phase=1)['gain']
               for k,p in enumerate(programs)]
        shadow['common' if shared else 'fresh'] = test[np.argmax(dev)]
    return dict(sid=sid, **job, programs=' '.join(programs), selected=programs[i],
                best_dev=max(gains), test=test[i], initial=float(initial.mean()),
                list_best=max(test), regret=max(test)-test[i],
                final_trial=test[-1], first_trial=test[0], **shadow,
                cpu_ms=sum(r.get('cpu_ns', 0) for r in rows)/1e6 if elapsed else '',
                seconds=elapsed if elapsed else '', test_by_program=json.dumps(test))


def exact(values):
    # Split the sign-flip distribution into two sorted halves.
    def sums(v):
        z = np.zeros(1)
        for x in v:
            z = np.r_[z-x, z+x]
        return np.sort(z)
    a, b = sums(values[::2]), sums(values[1::2])
    cutoff = abs(sum(values))-1e-12
    if cutoff <= 0:
        return 1.
    return 2*float((len(b)-np.searchsorted(b, cutoff-a)).sum())/(len(a)*len(b))


def interval(d):
    d = np.asarray(d)
    rng = np.random.default_rng(913)
    if len(d) == lab.BLOCKS:
        means = sum(rng.choice(row, (20000,len(row))).mean(1) for row in (d[::2],d[1::2]))/2
    else:
        means = rng.choice(d, (20000,len(d))).mean(1)
    return [float(d.mean()), *map(float, np.quantile(means,[.025,.975]))]


def summary(rows):
    result = {}
    for mode in ['agent', 'sweep', 'random']:
        sub = [r for r in rows if (r['sid'].startswith('R') if mode=='agent' else r['sid']==mode)]
        def v(col, shared):
            return np.array([float(r[col]) for r in sub if r['shared']==shared])
        metrics = {}
        for k in ['test', 'list_best', 'regret', 'first_trial', 'final_trial'] + (
                ['cpu_ms', 'seconds'] if mode=='agent' else []):
            a, b = v(k, True), v(k, False)
            metrics[k] = dict(common=float(a.mean()), fresh=float(b.mean()), delta=interval(a-b))
        d = v('test', True)-v('test', False)
        metrics['shadow'] = interval(sum(v('common', t)-v('fresh',t) for t in [True,False])/2)
        metrics['random_start'] = interval(d[::2])
        metrics['prepared_start'] = interval(d[1::2])
        if mode == 'agent':
            metrics['p'] = exact(d)
            metrics['wins'] = int((d>1e-12).sum())
            metrics['losses'] = int((d< -1e-12).sum())
        result[mode] = metrics
    return result


def main(destination):
    rows = [evaluate(*entry) for entry in lists(True)]
    destination.mkdir(exist_ok=True)
    with (destination/'results.csv').open('w') as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    stats = summary(rows)
    (destination/'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(stats['agent'])


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
