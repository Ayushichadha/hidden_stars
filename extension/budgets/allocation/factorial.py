"""Secondary two-by-two contrasts sharing the navigation study's interpretation."""
from pathlib import Path
import sys

import numpy as np

from analyze import COLUMNS, data, extract, write
from collect import REPS, AGES, loop


def factorial(info, arrays):
    scale = np.array([row['scale'] for row in info])
    task = np.array([row['task'] for row in info])
    age = np.array([row['age'] for row in info])
    strata = np.arange(0, len(info), REPS)
    draws = np.random.default_rng(7251).integers(REPS, size=(10000, len(strata), REPS),
                                                  dtype=np.int32)
    sample = draws + strata[None, :, None]
    rows = []
    for metric in ('test', 'optimism', 'discovery'):
        a, b, c, d = [arrays[metric][:, COLUMNS.index(key)]/scale for key in
                      ('paired_race', 'paired_fixed8', 'independent_race', 'independent_fixed8')]
        for key, values in [('paired', ((a-c)+(b-d))/2), ('race', ((a-b)+(c-d))/2),
                            ('interaction', (a-c)-(b-d))]:
            lo, hi = np.quantile(values[sample].mean((1, 2)), [.025, .975])
            row = dict(metric=metric, contrast=key, gap=values.mean(), lo=lo, hi=hi)
            for level in AGES:
                row['age_' + str(level)] = values[age == level].mean()
            for i in loop.TASKS:
                row['task_' + str(i)] = values[task == i].mean()
            rows.append(row)
    return rows


if __name__ == '__main__':
    where = Path(sys.argv[1])
    rows = factorial(*extract(*data(where)))
    write(where/'factorial.csv', rows)
    print(rows[:3])
