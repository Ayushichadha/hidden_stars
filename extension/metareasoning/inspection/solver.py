"""Finite observation trees with and without conditional scheduling.

Rows of x are observable histories. The utility array is indexed by row,
terminal clock and number of paid measurements. The initial symbol is free.
"""
from functools import lru_cache
from itertools import combinations, product
import numpy as np


def histories(h, k):
    return np.array(list(product(range(k), repeat=h)), dtype=np.int16)


def compress(x, k):
    return np.ravel_multi_index(x.T, (k,)*x.shape[1])


def aggregate(x, correct, k, step, charge, reference=None, stake=None, margin=0., weights=None):
    """Return additive payoffs for every response, grouped by reference history.

    For evidence against a fixed class, maximize negative log wealth. This
    keeps the same Bellman recursion as maximizing ordinary reward.
    """
    n, clocks = correct.shape
    h = clocks-1
    assert x.shape == (n,h)
    index = compress(x,k)
    counts = np.bincount(index, weights, minlength=k**h)
    rewards = np.empty((k**h, clocks, h))
    for t in range(clocks):
        gross = correct[:,t].astype(float) - t*step
        if stake is None:
            total = np.bincount(index, gross if weights is None else gross*weights, minlength=k**h)
            rewards[:,t,:] = total[:,None]-counts[:,None]*(charge*np.arange(h))
        else:
            for q in range(h):
                d = stake*(reference-gross+q*charge-margin)
                if np.any(d <= -1):
                    raise ValueError('invalid stake')
                v = -np.log1p(d)
                rewards[:,t,q] = np.bincount(index, v if weights is None else v*weights, minlength=k**h)
    return histories(h,k), rewards


def fit(x, values, method='adaptive'):
    """Exact class optimization. Each plan is a clock or [inspection, branches]."""
    h = x.shape[1]
    k = int(x.max()+1)
    assert values.shape == (len(x), h+1, h)
    if method not in ('adaptive','calendar','single','initial','repeated','clock'):
        raise ValueError(method)

    @lru_cache(None)
    def solve(indices, t, q, allowed):
        active = np.array(indices, dtype=int)
        if not len(active):
            return 0., t
        totals = values[active,t:,q].sum(0)
        clock = int(totals.argmax())
        best = float(totals[clock]), clock+t
        for j in (range(t+1,h) if allowed is None else allowed[:1]):
            next_menu = None if allowed is None else allowed[1:]
            groups = [solve(tuple(active[x[active,j]==a]),j,q+1,next_menu)
                      for a in range(k)]
            candidate = sum(g[0] for g in groups)
            if candidate > best[0]+1e-10:
                best = candidate, [j, [g[1] for g in groups]]
        return best

    if method == 'clock':
        return solve(tuple(range(len(x))), 0, 0, ())
    menus = [None]
    if method in ('initial','calendar','single'):
        limit = {'initial':0,'calendar':h-1,'single':1}[method]
        menus = [s for size in range(limit+1) for s in combinations(range(1,h),size)]
    if method == 'repeated':
        menus = [tuple(range(1,h))]
    roots = [max((solve(tuple(np.flatnonzero(x[:,0]==a)),0,0,m) for m in menus),
                 key=lambda p:p[0]) for a in range(k)]
    return sum(p[0] for p in roots), [0, [p[1] for p in roots]]


def run(plan, x):
    t = np.zeros(len(x), int)
    masks = np.zeros(len(x), int)

    def visit(tree, indices):
        if isinstance(tree, int):
            t[indices] = tree
            return
        j, branches = tree
        if j:
            masks[indices] += 1 << (j-1)
        for a, branch in enumerate(branches):
            visit(branch, indices[x[indices,j] == a])

    visit(plan, np.arange(len(x)))
    q = np.array([int(j).bit_count() for j in range(1 << (x.shape[1]-1))])
    return t, q[masks], masks
