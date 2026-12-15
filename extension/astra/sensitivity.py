"""Sensitivity to training composition. No selection on test outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiment import choose, load, predict, selected


def assess(train, test, n=500):
    rng = np.random.default_rng(52849)
    values = {k: [] for k in ('ridge', 'by_mse', 'by_utility')}
    weights = {k: [] for k in values}
    target = np.array([y for _, _, y in test])
    for _ in range(n):
        subset = []
        for seeds, x, y in train:
            idx = np.sort(rng.choice(len(x), 12, replace=False))
            subset.append((seeds[idx], x[idx], y[idx]))
        cv = choose(subset)
        b, d = map(np.array, zip(*(predict(x, y, z)
                                 for (_, x, y), (_, z, _) in zip(subset, test))))
        time = selected(target, b.argmax(-1))
        for k in values:
            w = 1.0 if k == 'ridge' else cv[k]
            weights[k].append(w)
            values[k].append((selected(target, (b + w*d).argmax(-1)) - time).mean())
    return {k:dict(p05_median_p95=np.quantile(v, [.05, .5, .95]).tolist(),
                   positive=int(np.sum(np.array(v) > 0)), draws=n,
                   selected_weights=dict(sorted(Counter(weights[k]).items())))
            for k, v in values.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load(args.archive)
    result = assess(data[:9], data[9:])
    (args.output / 'sensitivity.json').write_text(json.dumps(result, indent=2) + '\n')
