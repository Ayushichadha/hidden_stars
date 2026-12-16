"""Evaluate the fixed one-fortieth price protocol. Use integer fortieths until aggregation."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'cap'))
import policy

S = 40


def calendar(x):
    t = np.select([x[:, 0], x[:, 2], x[:, 3]], [0, 2, 3], default=5)
    return t, (t > 0).astype(int) + (t > 2)


def best_read(x, y):
    """One fixed initial group. Optimize pay-once gross total, then compare with no read."""
    base = y.sum(0)
    candidates = []
    for j in range(1, 5):
        sums = [y[x[:, j] == b, j:].sum(0) for b in range(2)]
        candidates.append((sum(int(u.max()) for u in sums), j,
                           [j + int(u.argmax()) for u in sums]))
    gross, j, response = max(candidates, key=lambda a: a[0])
    return dict(clock=int(base.argmax()), fixed_total=int(base.max()), read_at=j,
                after=response, read_total=gross, count=len(x),
                buy=bool(S*(gross-base.max()) > len(x)))


def plans(z, x, y):
    return {int(s): best_read(x[z == s], y[z == s]) for s in np.unique(z)}


def assign(groups, z, x, allow):
    t = np.zeros(len(x), int)
    q = t.copy()
    for s, a in groups.items():
        m = z == s
        if allow and a['buy']:
            q[m] = 1
            t[m] = np.take(a['after'], x[m, a['read_at']])
        else:
            t[m] = a['clock']
    return t, q


def maximum(errors, means, blocks):
    return sum((errors[:, k] @ means[k, :6]).max(1) for k in blocks)


def endpoints(z, u, v):
    keys, c = np.unique(np.column_stack((z, u, v)), axis=0, return_counts=True)
    blocks = [np.flatnonzero(keys[:, 0] == s) for s in np.unique(z)]
    means = keys[:, 1:].astype(float) / S
    rng = np.random.default_rng(734099800)
    draws = []
    for _ in range(80):
        wt = (rng.multinomial(len(z), c / len(z), 250) - c) / len(z)
        draws.append(np.column_stack((maximum(wt, means, blocks), wt @ means[:, 6])))
    return np.quantile(np.vstack(draws), .975, axis=0)


def main(dest):
    data = np.load(ROOT / 'data/cohort.npz')
    z, x, y = [data[k].astype(np.int64) for k in ['z', 'x', 'y']]
    fit = json.loads((ROOT.parent / 'cap/policies.json').read_text())['0.01']
    t, q, _ = policy.deploy(fit, x)
    assert np.array_equal((t, q), calendar(x.astype(bool)))
    a, b = policy.reactive(x)
    exact, binary = plans(z, x, y), plans(x[:, 0], x, y)
    idx = np.arange(len(y))
    target = S*y[idx, t]-q
    e = endpoints(z, target[:, None]-S*y, target-S*y[idx, a]+b)
    rows = {}
    for name, (j, r) in [('frozen', (t, q)), ('initial', assign(exact, z, x, False)),
                         ('repeated', (a, b)), ('one_size', assign(exact, z, x, True)),
                         ('one_bit', assign(binary, x[:, 0], x, True))]:
        response = y[idx, j]
        diff = target-S*response+r
        gross = y[idx, t]-response
        rows[name] = dict(gross=float(response.mean()), total=int(response.sum()),
                          reads=int(r.sum()), net=float((S*response-r).mean()/S),
                          gain=float(diff.mean()/S), switches=np.bincount(j, minlength=6).tolist(),
                          changed=int((t != j).sum()), counts=np.bincount(r, minlength=5).tolist(),
                          gross_wtl=np.bincount(1-np.sign(gross), minlength=3).tolist(),
                          net_wtl=np.bincount(1-np.sign(diff), minlength=3).tolist())
    for name, error in zip(['initial', 'repeated'], e):
        rows[name]['lower'] = rows[name]['gain'] - float(error)
    dest.mkdir(exist_ok=True)
    summary = dict(n=len(x), means=y.mean(0).tolist(), policies=rows, sizes=exact, bits=binary)
    (dest/'results.json').write_text(json.dumps(summary, indent=2)+'\n')
    with (dest/'strata.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['size', 'count', *['total_'+str(j) for j in range(6)],
                    'frozen_total', 'reads', 'threshold_total', 'threshold_reads'])
        for s in exact:
            k = idx[z == s]
            w.writerow([s, len(k), *y[k].sum(0), y[k,t[k]].sum(), q[k].sum(),
                        y[k,a[k]].sum(), b[k].sum()])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
