"""Offline accounting and paired hierarchical comparison. NumPy only."""
from pathlib import Path
import argparse
import csv
import gzip
import io
import json

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ['uniform/shared', 'uniform/separate', 'halving/shared', 'halving/separate']
POLICIES = ['frontier', 'door', 'clock16', 'clock32', 'stalled', 'distance', 'alternate', 'revisit']
LEVELS = ['GoToObjMazeS4', 'GoToObjMazeS6', 'GoToOpen', 'GoTo']
PREVIOUS = [0, 0, 1, 1]
BLOCKS, MISSIONS, DRAWS = 24, 320, 20000
NAMES = METHODS + ['previous', 'random']
CONTRASTS = {
    'shared_minus_separate': [.5, -.5, .5, -.5, 0, 0],
    'halving_minus_uniform': [-.5, -.5, .5, .5, 0, 0],
    'shared_minus_separate_uniform': [1, -1, 0, 0, 0, 0],
    'shared_minus_separate_halving': [0, 0, 1, -1, 0, 0],
    'halving_minus_uniform_shared': [-1, 0, 1, 0, 0, 0],
    'halving_minus_uniform_separate': [0, -1, 0, 1, 0, 0],
    'interaction': [-1, 1, 1, -1, 0, 0],
    'uniform_shared_minus_previous': [1, 0, 0, 0, -1, 0],
    'halving_shared_minus_previous': [0, 0, 1, 0, -1, 0],
    'uniform_shared_minus_random': [1, 0, 0, 0, 0, -1],
    'halving_shared_minus_random': [0, 0, 1, 0, 0, -1],
}


def read(path, split):
    file = path / (split + '.jsonl')
    if file.exists():
        data = file.read_bytes()
    else:
        data = gzip.decompress(file.with_suffix('.jsonl.gz').read_bytes())
    return data, [json.loads(s) for s in data.splitlines()]


def arrays(search, test):
    assert len(search) == 4*BLOCKS*4 and len(test) == 4*8
    outcomes = np.full((4, MISSIONS, 8), -1)
    for row in test:
        outcomes[row['level'], :, row['program']] = [v[2] for v in row['log']]
    assert set(np.unique(outcomes)) == {0, 1}
    choices = np.full((4, BLOCKS, 4), -1)
    for row in search:
        choices[row['level'], row['block'], METHODS.index(row['method'])] = row['program']
    assert choices.min() >= 0
    return outcomes, choices


def means(values, choices):
    """values[replicate,program] and choices[replicate,block,method]."""
    return values[np.arange(len(values))[:, None, None], choices].mean(axis=1)


def comparisons(outcomes, choices):
    rng = np.random.default_rng(117320)
    samples = np.zeros((DRAWS, len(NAMES)))
    point = []
    for l in range(4):
        val = outcomes[l].mean(0)
        exact = val[choices[l]].mean(0).tolist()
        point.append(exact + [float(val[PREVIOUS[l]]), float(val.mean())])
        # Draw independent clusters within a level. Each sampled mission applies
        # to every selected policy and every resampled search in that level.
        for first in range(0, DRAWS, 500):
            resampled = choices[l, rng.integers(BLOCKS, size=(500, BLOCKS))]
            v = outcomes[l, rng.integers(MISSIONS, size=(500, MISSIONS))].mean(1)
            sub = samples[first:first+500]
            sub[:, :4] += means(v, resampled)/4
            sub[:, 4] += v[:, PREVIOUS[l]]/4
            sub[:, 5] += v.mean(1)/4
    point = np.array(point)
    def comparison(key):
        w = np.array(CONTRASTS[key])
        interval = np.quantile(samples @ w, [.025, .975])
        return dict(mean=float(point.mean(0) @ w), lo=float(interval[0]),
                    hi=float(interval[1]), levels=(point @ w).tolist())
    return point, {k: comparison(k) for k in CONTRASTS}


def accounting(rows):
    return dict(episodes=sum(len(r['log']) for r in rows),
                actions=sum(sum(len(v[3]) for v in r['log']) for r in rows),
                cpu_s=sum(r['cpu_ns'] for r in rows)*1e-9,
                elapsed_s=sum(r['elapsed_ns'] for r in rows)*1e-9)


def run(path):
    search = read(path, 'search')[1]
    test = read(path, 'holdout')[1]
    outcomes, choices = arrays(search, test)
    point, estimates = comparisons(outcomes, choices)
    report = dict(levels=LEVELS, policies=POLICIES,
                  holdout_solved=outcomes.sum(1).tolist(), search=accounting(search),
                  holdout=accounting(test), methods={}, contrasts=estimates)
    for j, name in enumerate(NAMES):
        entry = dict(test=float(point[:, j].mean()), by_level=point[:, j].tolist())
        if name in METHODS:
            rows = [r for r in search if r['method'] == name]
            apparent = float(np.mean([r['apparent'] for r in rows]))
            entry.update(apparent=apparent, gap=apparent-entry['test'],
                         selected=np.bincount(choices[:, :, j].ravel(), minlength=8).tolist(),
                         **accounting(rows))
        report['methods'][name] = entry
    csvbuf = io.StringIO()
    writer = csv.writer(csvbuf, lineterminator='\n')
    writer.writerow(['level','block','method','selected','apparent','holdout_solved',
                     'holdout_n','cpu_ns','elapsed_ns','actions','distinct_seeds'])
    for r in search:
        l, p = r['level'], r['program']
        writer.writerow([LEVELS[l],r['block'],r['method'],POLICIES[p],r['apparent'],
                         outcomes[l, :, p].sum(), MISSIONS, r['cpu_ns'], r['elapsed_ns'],
                         sum(len(v[3]) for v in r['log']),len({v[1] for v in r['log']})])
    return report, csvbuf.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path, nargs='?', default=HERE/'raw')
    args = parser.parse_args()
    result, csv_text = run(args.path)
    (args.path/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    (args.path/'searches.csv').write_text(csv_text)
    print(json.dumps(result, indent=2))
