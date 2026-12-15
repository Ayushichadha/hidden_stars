"""Exploratory full-information evaluation on Astrax fresh-action-v1.

Requires NumPy. No cloud calls. Input archive is read in memory.
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

SHA256 = "7f0d8e110cd54c7c127223e8c61338d2a63297d49d9f6adc7f478c1d13a3600e"
TASKS = ("packing26", "packing32", "autoconvolution64")
ACTIONS = ("local", "moderate", "restart")
WINDOWS = (4, 6, 7)
WEIGHTS = np.arange(11) / 10
DRAWS = 20000


def check(task, values):
    """Recompute terminal objective with rational arithmetic on stored floats."""
    v = list(map(Fraction, values))
    if task == "autoconvolution64":
        if len(v) != 64 or min(v) < 0 or sum(v) == 0:
            raise ValueError("Invalid coefficients")
        scale = max(t.denominator for t in v)
        ints = [int(t * scale) for t in v]
        conv = [0] * 127
        for i, a in enumerate(ints):
            for j, b in enumerate(ints):
                conv[i + j] += a * b
        return -float(Fraction(128 * max(conv), sum(ints) ** 2))
    if len(v) != 3 * int(task[7:]):
        raise ValueError("Invalid packing size")
    circles = list(zip(v[::3], v[1::3], v[2::3]))
    for i, (x, y, r) in enumerate(circles):
        if r < 0 or min(x, y, 1 - x, 1 - y) < r:
            raise ValueError("Invalid boundary")
        for a, b, c in circles[:i]:
            if (x - a)**2 + (y - b)**2 < (r + c)**2:
                raise ValueError("Overlap")
    return float(sum(v[2::3]))


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected evidence archive")
    cells = {}
    with tarfile.open(path, 'r:gz') as tar:
        for split, count, offset in [('train', 48, 0), ('test', 24, 1000)]:
            for k, task in enumerate(TASKS):
                scale = 2 if k == 2 else np.sqrt(int(task[7:]) / np.pi)
                for i in range(count):
                    seed = 2027000000 + 10000 * k + offset + i
                    window = WINDOWS[i % 3]
                    name = f'outputs/fresh-action-v1/{split}-{seed}.json'
                    row = json.load(tar.extractfile(name))
                    if (row['task'], row['seed'], row['window']) != (task, seed, window):
                        raise ValueError("Partition mismatch")
                    x = row['x']
                    if len(x) != 16 or not np.isfinite(x).all() or x[0] != 1 - window / 8:
                        raise ValueError("Invalid observation")
                    terminal = row['terminal']
                    if tuple(t['action'] for t in terminal) != ACTIONS:
                        raise ValueError("Action mismatch")
                    for t in terminal:
                        if check(task, t['construction']) != t['score']:
                            raise ValueError("Construction score mismatch")
                    y = np.array([t['score'] for t in terminal]) / scale
                    cells.setdefault((split, task, window), []).append((seed, x, y - y.mean()))
    return [tuple(np.array(a) for a in zip(*cells[split, t, w]))
            for split in ('train', 'test') for t in TASKS for w in WINDOWS]


def predict(x, y, z):
    """Return time-only scores and a state correction for each query."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    active = sd > 1e-10 * np.maximum(1, np.abs(mu))
    u = ((x - mu)[:, active]) / sd[active]
    q = ((z - mu)[:, active]) / sd[active]
    base = y.mean(axis=0)
    coef = np.linalg.solve(u.T @ u + 10 * np.eye(u.shape[1]), u.T @ (y - base))
    return np.broadcast_to(base, (len(z), 3)), q @ coef


def selected(y, action):
    return np.take_along_axis(y, action[..., None], axis=-1)[..., 0]


def choose(train):
    """Use one common shrinkage factor, learned only from training rows."""
    oof = []
    for _, x, y in train:
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            base, delta = predict(x[keep], y[keep], x[i:i+1])
            oof.append((base[0], delta[0], y[i]))
    b, d, target = map(np.array, zip(*oof))
    scores = b + WEIGHTS[:, None, None] * d
    mse = np.mean((scores - target)**2, axis=(1, 2))
    utility = selected(target[None], scores.argmax(-1)).mean(axis=1)
    return dict(grid=WEIGHTS.tolist(), mse=mse.tolist(),
                utility=utility.tolist(), by_mse=float(WEIGHTS[mse.argmin()]),
                by_utility=float(WEIGHTS[utility.argmax()]))


def decompose(y, action, baseline):
    """Split gains into changed action frequencies and within-cell matching."""
    realized = selected(y, action)
    random_mean = selected(np.broadcast_to(y.mean(axis=-2, keepdims=True), y.shape), action)
    mix = (random_mean - selected(y, baseline)).mean(axis=-1)
    match = (realized - random_mean).mean(axis=-1)
    return mix, match


def interval(x):
    return np.quantile(x, [.025, .975]).tolist()


def evaluate(y, base, scores, resamples, permutations):
    a = scores.argmax(-1)
    b = base.argmax(-1)
    gain = selected(y, a) - selected(y, b)
    mix, match = decompose(y, a, b)
    # Draw entire records, preserving all three counterfactual outcomes.
    cell = np.arange(len(y))[None, :, None]
    sampled = (cell, resamples)
    bm, bt = decompose(y[sampled], a[sampled], b[sampled])
    null = (selected(y[None], a[cell, permutations]) - selected(y, b)).mean(axis=(1, 2))
    return dict(changes=int((a != b).sum()), wins=int((gain > 0).sum()),
                losses=int((gain < 0).sum()), mse=float(np.mean((scores - y)**2)),
                gain=float(gain.mean()), ci95=interval((bm + bt).mean(axis=1)),
                action_mix=float(mix.mean()), matching=float(match.mean()),
                mix_ci95=interval(bm.mean(axis=1)), matching_ci95=interval(bt.mean(axis=1)),
                tiny_nonzero=int(((abs(gain)>0) & (abs(gain)<1e-11)).sum()),
                perm_p_greater=float((1 + np.sum(null >= gain.mean() - 1e-15)) / (len(null) + 1)),
                tasks={t:dict(changes=int((a[k:k+3] != b[k:k+3]).sum()),
                              gain=float(gain[k:k+3].mean()),
                              action_mix=float(mix[k:k+3].mean()),
                              matching=float(match[k:k+3].mean()))
                       for k, t in zip(range(0, 9, 3), TASKS)})


def analyze(train, test, output):
    cv = choose(train)
    b, d = map(np.array, zip(*(predict(x, y, z)
                             for (_, x, y), (_, z, _) in zip(train, test))))
    target = np.array([y for _, _, y in test])
    predicted = dict(time=b, ridge=b+d, cv_mse=b+cv['by_mse']*d,
                     cv_utility=b+cv['by_utility']*d)
    oracle = dict(cell_hindsight=np.broadcast_to(target.mean(1, keepdims=True), target.shape),
                  state_hindsight=target)
    rng = np.random.default_rng(7351)
    resamples = rng.integers(8, size=(9, DRAWS, 8)).transpose(1, 0, 2)
    permutations = rng.random((DRAWS, 9, 8)).argsort(axis=2)
    stats = {n:evaluate(target, b, s, resamples, permutations)
             for n, s in {**predicted, **oracle}.items()}
    for name in oracle:
        for key in ('mse', 'ci95', 'perm_p_greater', 'mix_ci95', 'matching_ci95'):
            del stats[name][key]
    with (output / 'decisions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['task','window','seed',*ACTIONS,*predicted,*oracle])
        for i, (seeds, _, y) in enumerate(test):
            for j, seed in enumerate(seeds):
                writer.writerow([TASKS[i//3],WINDOWS[i%3],seed,*y[j],
                                 *(ACTIONS[s[i,j].argmax()] for s in {**predicted, **oracle}.values())])
    result = dict(archive_sha256=SHA256, training_cv=cv, paired_test=stats)
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load(args.archive)
    analyze(data[:9], data[9:], args.output)
