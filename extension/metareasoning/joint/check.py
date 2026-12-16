"""Independent arithmetic from printed strata and an optional secondary contrast."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
rows = [list(map(int, row)) for row in list(csv.reader((root/'data/strata.csv').open()))[1:]]
n = sum(r[1] for r in rows)
assert n == 65536
initial = sum(max(r[2:8]) for r in rows)
gross, reads, repeated, checks = (sum(r[k] for r in rows) for k in range(8,12))
assert (gross, reads, initial, repeated, checks) == (2447856, 68896, 2444994, 2448368, 103407)
print('Frozen net mean', (gross-reads/40)/n)
print('Gain over exact initial size', (40*(gross-initial)-reads)/(40*n))
print('Gain over repeated checking', (40*(gross-repeated)+checks-reads)/(40*n))
print('Sample price crossings', (repeated-gross)/(checks-reads), (gross-initial)/reads)
prior = json.loads((root.parent/'confirmation/results.json').read_text())
for price in ('0.01','0.03'):
    a = prior[price]
    print('Development score at 0.025 for', price, a['gross']-.025*a['queries'])


def secondary():
    """Exploratory paired normal interval with a fixed comparison at window two."""
    import numpy as np
    d = np.load(root/'data/cohort.npz')
    x, y = (d[k].astype(int) for k in ('x','y'))
    active = x[:, 2] == 0
    extra = np.where(active & (x[:, 3] == 1), y[:, 3]-y[:, 5], 0)
    assert extra.sum() == 349 and active.sum() == 13861
    net = (40*extra-active)/40
    print('Second inspection, break-even charge', extra.sum()/active.sum())
    print('Mean and nominal paired 95% interval', net.mean(),
          net.mean() + np.array([-1, 1])*1.96*net.std(ddof=1)/np.sqrt(n))


if __name__ == '__main__':
    import sys
    if '--secondary' in sys.argv:
        secondary()
