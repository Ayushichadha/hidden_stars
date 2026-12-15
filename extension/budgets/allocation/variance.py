"""Post hoc variance diagnostic from unused worker outcomes on the test starts."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from analyze import data, write
from collect import ANCHORS, AGES, fit, loop


def variance_table(episodes, cases):
    task = np.array([r['task'] for r in episodes])
    ages = np.array([r['age'] for r in episodes])
    archive = {i: fit(i)[1][0].mean() for i in loop.TASKS}
    scale = np.array([archive[q] for q in task])
    gains = (cases[:, :, 1:] - cases[:, :, :1])/scale[:, None, None]
    a, b = np.array(list(combinations(ANCHORS, 2))).T
    variances = gains.var(axis=1, ddof=1)
    unpaired = variances[:, a] + variances[:, b]
    paired = (gains[:, :, a] - gains[:, :, b]).var(axis=1, ddof=1)
    rows = []
    for i in ('all', *loop.TASKS):
        for h in ('all', *AGES):
            mask = np.ones(len(task), bool)
            if i != 'all':
                mask &= task == i
            if h != 'all':
                mask &= ages == h
            p, u = paired[mask], unpaired[mask]
            rows.append(dict(task=i, age=h, campaigns=int(mask.sum()),
                             pairs=len(a), paired=p.mean(), independent=u.mean(),
                             ratio=p.sum()/u.sum(), reduced=int((p < u).sum()),
                             increased=int((p > u).sum())))
    return rows


if __name__ == '__main__':
    where = Path(sys.argv[1])
    rows = variance_table(*data(where))
    write(where/'variance.csv', rows)
    for row in rows:
        if row['age'] == 'all':
            print(row)
