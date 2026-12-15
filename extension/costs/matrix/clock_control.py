"""Post hoc count-matched randomized stopping control using full traces."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def compare(scores, calls):
    # A single independent flip selects one of two lengths before any observation.
    count = calls.mean()
    short = int(np.floor(count))
    long = min(short + 1, scores.shape[1])
    p = count - short
    clock = (1 - p) * scores[:, short - 1] + p * scores[:, long - 1]
    early = scores[np.arange(len(scores)), calls - 1]
    return np.array([count, short, long, p, clock.mean() / np.sqrt(10),
                     early.mean() / np.sqrt(10), (early - clock).mean() / np.sqrt(10)])


def envelope(scores, calls):
    # Linear optimization over a simplex with one extra budget constraint.
    means = scores.mean(axis=0) / np.sqrt(10)
    limit = calls.mean()
    candidates = []
    for a, low in enumerate(means, start=1):
        if a > limit:
            continue
        candidates.append((low, a, a, 0.))
        for b in range(a+1, len(means)+1):
            if b >= limit:
                p = (limit-a) / (b-a)
                candidates.append(((1-p)*low + p*means[b-1], a, b, p))
    return max(candidates)


def estimate(scores, calls):
    result = compare(scores, calls)
    # Refit the count match in each delete-block replicate.
    blocks = np.arange(len(calls)) // (len(calls) // 64)
    jack = []
    for i in range(64):
        keep = blocks != i
        jack.append(compare(scores[keep], calls[keep])[-1])
    err = 1.99834 * np.std(jack) * np.sqrt(63)
    best, a, b, p = envelope(scores, calls)
    return [*result, result[-1] - err, result[-1] + err,
            a, b, p, best, result[5] - best]


def summarize(out=HERE):
    with np.load(out / 'stop.npz') as data:
        scores, rows = data['scores'], data['rows']
    with (out / 'clock.csv').open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow('tactic calls short long p_long clock_score early_score '
                        'early_minus_clock lo hi best_short best_long best_p_long best_score '
                        'early_minus_best'.split())
        for j, tactic in ((0, 'W'), (2, 'T')):
            stats = estimate(scores[:, j], rows[:, j+1, 2])
            writer.writerow([tactic, *[f'{x:.9f}' for x in stats]])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('output', nargs='?', type=Path, default=HERE)
    summarize(parser.parse_args().output)
