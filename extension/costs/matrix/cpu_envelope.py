"""Refit the CPU-constrained empirical upper envelope in every resample."""
import argparse
import csv
from pathlib import Path

from cpu_collect import JOBS
import numpy as np


def best(cost, score, budget):
    """Each row is one problem, each column one fixed strategy."""
    if np.any(cost.min(axis=1) > budget):
        raise ValueError('Infeasible budget')
    values = np.where(cost <= budget[:, None], score, -np.inf)
    low = values.argmax(axis=1)
    high = low.copy()
    weight = np.zeros_like(budget, dtype=float)
    optimum = values.max(axis=1).astype(float)
    for a in range(cost.shape[1]):
        for b in range(cost.shape[1]):
            if a == b:
                continue
            ok = (cost[:, a] < budget) & (budget < cost[:, b])
            p = np.divide(budget - cost[:, a], cost[:, b] - cost[:, a],
                          out=np.zeros_like(weight), where=ok)
            better = (1-p)*score[:, a] + p*score[:, b]
            keep = ok & (better > optimum)
            optimum[keep] = better[keep]
            low[keep], high[keep], weight[keep] = a, b, p[keep]
    return optimum, low, high, weight


def label(i):
    tactic, n = JOBS[i]
    return tactic + (str(n) if n else '-stop')


def summarize(out):
    data = np.load(out / 'cpu.npz')['rows']
    means = data.mean(axis=0)
    with (out / 'cpu_endpoints.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['job', 'cpu_us', 'wall_us', 'calls', 'score'])
        for i, row in enumerate(means):
            stats = [row[0]/1000, row[1]/1000, row[2], row[3]/np.sqrt(10)]
            writer.writerow([label(i), *[f'{x:.9f}' for x in stats]])
    blocks = data.reshape(64, -1, len(JOBS), data.shape[-1]).mean(axis=1)
    rng = np.random.default_rng(146220000)
    weights = rng.multinomial(64, np.full(64, 1/64), size=5000)
    weights = np.vstack([np.ones(64), weights]) / 64
    cpu = (weights @ blocks[:, :, 0]) / 1000
    score = (weights @ blocks[:, :, 3]) / np.sqrt(10)
    with (out / 'cpu_envelope.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('rule controls budget_us stop_score cheap costly p_costly '
                        'best_score gap bootstrap_lo bootstrap_hi'.split())
        for target in [18, 19]:
            for allowed in [JOBS[target][0], 'WT']:
                ids = [i for i, (p, n) in enumerate(JOBS) if n and p in allowed]
                optimal, a, b, prob = best(cpu[:, ids], score[:, ids], cpu[:, target])
                delta = score[:, target] - optimal
                lo, hi = np.quantile(delta[1:], [.025, .975])
                row = [label(target), allowed, cpu[0, target], score[0, target],
                       label(ids[a[0]]), label(ids[b[0]]), prob[0], optimal[0], delta[0], lo, hi]
                writer.writerow([x if isinstance(x, str) else f'{x:.9f}' for x in row])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)
