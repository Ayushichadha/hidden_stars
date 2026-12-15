"""Format a Markdown evidence table from unrounded data."""
from pathlib import Path
import argparse
import json

from analyze import HERE, LEVELS


def tables(folder):
    result = json.loads((folder/'summary.json').read_text())
    variance = json.loads((folder/'variance.json').read_text())
    search, hold = result['search'], result['holdout']
    text = [
        '| Allocation and resets | Apparent (%) | Test (%) | Gap (points) | CPU per search (ms) | Elapsed per search (ms) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, r in result['methods'].items():
        if 'apparent' in r:
            text.append(f"| {name} | {100*r['apparent']:.3f} | {100*r['test']:.3f} | "
                        f"{100*r['gap']:+.3f} | {r['cpu_s']*1000/96:.2f} | {r['elapsed_s']*1000/96:.2f} |")
        else:
            text.append(f"| {name} | — | {100*r['test']:.3f} | — | — | — |")
    text.extend(['', 'Apparent success uses all development episodes assigned to the selected program. '
                     'Test success uses the same number of fresh missions for every program. '
                     'The gap is apparent minus test success. The timing covers all 72 development episodes, '
                     'including the controller, resets, planning and simulation. '
                     'The timer excludes environment setup, warmup, serialization and offline evaluation.',
                 '',
                 '| Paired difference | Mean (points) | 95% bootstrap range |',
                 '|---|---:|---:|'])
    for k, label in [('shared_minus_separate', 'Shared minus separate'),
                     ('shared_minus_separate_uniform', 'Shared minus separate, uniform'),
                     ('shared_minus_separate_halving', 'Shared minus separate, halving'),
                     ('halving_minus_uniform', 'Halving minus uniform'),
                     ('interaction', 'Shared effect under halving minus shared effect under uniform')]:
        e = result['contrasts'][k]
        text.append(f"| {label} | {100*e['mean']:+.3f} | [{100*e['lo']:+.3f}, {100*e['hi']:+.3f}] |")
    text.extend(['', f"Search consumed {search['cpu_s']:.3f} CPU seconds over "
                 f"{search['episodes']:,} episodes and {search['actions']:,} primitive actions. "
                 f"Held-out evaluation consumed {hold['cpu_s']:.3f} CPU seconds over "
                 f"{hold['episodes']:,} episodes and {hold['actions']:,} actions. "
                 'See the [host and source manifest](raw/manifest.json).',
                 '', '### Why matched missions might help',
                 '', 'For two programs the variance of their success difference equals the sum of marginal '
                 'variances minus twice the covariance. Shared resets can cancel some variation in mission '
                 'difficulty. The table averages sample variances over the 28 unordered pairs of programs. '
                 'The separate column uses sums of marginal variances, equivalent to setting covariance to zero. '
                 'This [secondary diagnostic](mechanism.md) was added during search collection, before holdout. '
                 'It does not account for discontinuous selection or tie breaking.',
                 '', '| Level | Shared variance | Separate variance | Ratio |',
                 '|---|---:|---:|---:|'])
    for name in LEVELS + ['mean']:
        v = variance[name]
        text.append(f"| {name} | {v['paired']:.4f} | {v['separate']:.4f} | {v['ratio']:.3f} |")
    return '\n'.join(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, nargs='?', default=HERE/'raw')
    print(tables(parser.parse_args().folder))
