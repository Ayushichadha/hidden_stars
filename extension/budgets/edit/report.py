"""Reconstruct final recommendations and estimate matched differences."""
import csv
import json
from pathlib import Path
import numpy as np
from study import ROOT


def summarize():
    with (ROOT/'heldout.csv').open() as file:
        scores = {(int(r['block']), r['program']): float(r['score']) for r in csv.DictReader(file)}
    policies = {}
    times = {}
    for line in (ROOT/'logs.jsonl').read_text().splitlines():
        r = json.loads(line)
        for d, i in r['choices'].items():
            key = r['method']+'_'+d
            policies.setdefault(key, {})[r['block']] = scores[r['block'], r['rows'][i]['p']]
            times.setdefault(key, []).append(r['cpu_ns']/1e6)
    x = {k: np.array([v[b] for b in range(500,692)]) for k,v in policies.items()}
    rng = np.random.default_rng(4811)
    indices = np.hstack([2*rng.integers(96,size=(10000,96))+k for k in range(2)])
    def contrast(a,b):
        d = x[a]-x[b]
        return [float(d.mean()),*map(float,np.quantile(d[indices].mean(1),[.025,.975]))]
    comparisons = [('incumbent_pooled','incumbent_common'), ('incumbent_common','last_common'),
                   ('incumbent_common','incumbent_fresh'), ('incumbent_common','random_common'),
                   ('incumbent_pooled','incumbent_confirm'), ('random_common','random_fresh')]
    return dict(scores={k:np.mean(x[k]) for k in sorted(x)},
                mean_cpu_ms={k:np.mean(times[k]) for k in sorted(x)},
                differences={a+' vs '+b:contrast(a,b) for a,b in comparisons})


if __name__=='__main__':
    print(json.dumps(summarize(), indent=2))
