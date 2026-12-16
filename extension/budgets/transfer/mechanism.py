"""Descriptive source of variance for estimating differences of success rates."""
from itertools import combinations
import json

import numpy as np

import analyze as a


def variance(outcomes):
    paired = []
    separate = []
    for p, q in combinations(range(8), 2):
        x, y = outcomes[:, :, p], outcomes[:, :, q]
        paired.append((x-y).var(axis=1, ddof=1))
        separate.append(x.var(axis=1, ddof=1)+y.var(axis=1, ddof=1))
    report = {}
    xx, yy = map(lambda rows: np.mean(rows, axis=0), (paired, separate))
    for l, name in enumerate(a.LEVELS + ['mean']):
        x, y = (xx[l], yy[l]) if l < 4 else (xx.mean(), yy.mean())
        report[name] = dict(paired=float(x), separate=float(y), ratio=float(x/y))
    return report


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument('path', type=Path, nargs='?', default=a.HERE/'raw')
    args = p.parse_args()
    data, _ = a.arrays(a.read(args.path,'search')[1], a.read(args.path,'holdout')[1])
    result = json.dumps(variance(data), indent=2)+'\n'
    (args.path/'variance.json').write_text(result)
    print(result)
