"""Compute paired estimates conditional on the chosen eight problem generators."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from collect import AGES, ARMS, POLICIES, REPS, TEST, design, fit, loop

COLUMNS = [a + '_' + p for a in ARMS for p in POLICIES] + ['archive', 'first', 'hindsight']


def data(where):
    with gzip.open(where/'campaigns.jsonl.gz', 'rt') as stream:
        episodes = [json.loads(line) for line in stream]
    cases = np.load(where/'test.npz')['values']
    assert cases.shape == (len(episodes), TEST, 17) and np.isfinite(cases).all()
    assert len(episodes) == len(design())
    return episodes, cases


def extract(episodes, cases):
    scales = {i: float(fit(i)[1][0].mean()) for i in loop.TASKS}
    metrics = ['selected', 'test', 'discovery', 'in_sample', 'cpu_ms', 'dispatch_ms',
               'wall_ms', 'starts', 'arms', 'setup_evals']
    arrays = {k: np.full((len(episodes), len(COLUMNS)), np.nan) for k in metrics}
    info = []
    for j, (ep, x, design_row) in enumerate(zip(episodes, cases, design(), strict=True)):
        i, age, base = design_row
        assert (ep['task'], ep['age'], ep['base']) == (i, age, base)
        values = (x[:, 1:] - x[:, :1]).mean(axis=0)
        row = dict(task=i, age=age, base=base, scale=scales[i], initial_mean=x[:, 0].mean())
        info.append(row)
        strategies = {r['arm']+'_'+r['policy']: r for r in ep['logs']}
        for k, key in enumerate(COLUMNS):
            if key in strategies:
                result = strategies[key]
                plan = result['chosen']
                trials = result['trials']
                arrays['discovery'][j, k] = max(v-ep['roots'][str(off)] for p, off, v in trials)
                arrays['in_sample'][j, k] = result['mean']
                arrays['cpu_ms'][j, k] = result['total_ns']/1e6
                arrays['dispatch_ms'][j, k] = (result['total_ns']-result['path_ns'])/1e6
                arrays['wall_ms'][j, k] = result['total_wall_ns']/1e6
                arrays['starts'][j, k] = len({off for p, off, v in trials})
                arrays['arms'][j, k] = len({p for p, off, v in trials})
                arrays['setup_evals'][j, k] = arrays['starts'][j, k]*(1+age)
            else:
                plan = int(values.argmax()) if key == 'hindsight' else ep['refs'][key]
            arrays['selected'][j, k] = plan
            arrays['test'][j, k] = values[plan]
    arrays['optimism'] = arrays['in_sample'] - arrays['test']
    return info, arrays


def aggregate(info, arrays):
    scale = np.array([row['scale'] for row in info])[:, None]
    task = np.array([row['task'] for row in info])
    age = np.array([row['age'] for row in info])
    scores = {m: arrays[m]/scale for m in ('test', 'in_sample', 'discovery', 'optimism')}
    rest = {m: a for m, a in arrays.items() if m not in scores and m != 'selected'}
    summary = []
    for k, key in enumerate(COLUMNS):
        row = dict(policy=key)
        for metric, a in (scores | rest).items():
            if np.isfinite(a[:, k]).all():
                row[metric] = a[:, k].mean()
        for level in AGES:
            row['age_' + str(level)] = scores['test'][age == level, k].mean()
        summary.append(row)
    bytask = []
    for i in loop.TASKS:
        row = dict(task=i, name=loop.TASKS[i], scale=scale[task == i, 0][0])
        for k, key in enumerate(COLUMNS):
            row[key] = arrays['test'][task == i, k].mean()
        bytask.append(row)
    return summary, bytask


def bootstrap(info, arrays):
    scale = np.array([row['scale'] for row in info])
    strata = np.arange(0, len(info), REPS)
    draws = np.random.default_rng(7251).integers(REPS, size=(10000, len(strata), REPS),
                                                  dtype=np.int32)
    sample = draws + strata[None, :, None]
    contrasts = []
    for metric in ('test', 'discovery', 'optimism'):
        pairs = [('paired_race', 'independent_race'), ('paired_race', 'paired_fixed8')]
        pairs += [('paired_'+p, 'independent_'+p) for p in POLICIES[1:]]
        pairs += [('paired_race', 'paired_'+p) for p in POLICIES[2:]]
        if metric == 'test':
            pairs += [('paired_race', p) for p in ['archive', 'first', 'hindsight']]
        for k, (a, b) in enumerate(pairs):
            d = (arrays[metric][:, COLUMNS.index(a)]-arrays[metric][:, COLUMNS.index(b)])/scale
            pooled = d[sample].mean((1, 2))
            lo, hi = np.quantile(pooled, [.025, .975])
            contrasts.append(dict(metric=metric, a=a, b=b,
                                  primary=int(metric == 'test' and k < 2),
                                  gap=d.mean(), lo=lo, hi=hi,
                                  wins=int((d>0).sum()), ties=int((d==0).sum()),
                                  losses=int((d<0).sum())))
    return contrasts


def write(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def save(where):
    episodes, cases = data(where)
    info, arrays = extract(episodes, cases)
    summary, task = aggregate(info, arrays)
    contrasts = bootstrap(info, arrays)
    write(where/'summary.csv', summary)
    write(where/'contrasts.csv', contrasts)
    write(where/'tasks.csv', task)
    write(where/'outcomes.csv', [row | dict(policy=p, selected=int(arrays['selected'][j, k]),
                                              test_improvement=arrays['test'][j, k])
                                 for j, row in enumerate(info) for k, p in enumerate(COLUMNS)])
    print([r for r in contrasts if r['primary']])


if __name__ == '__main__':
    save(Path(sys.argv[1]))
