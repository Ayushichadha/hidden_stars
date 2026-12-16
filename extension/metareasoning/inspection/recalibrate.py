"""Follow-up after the noise shift. Reuse the stress set for fitting only."""
from pathlib import Path
import json
import sys
import numpy as np
import design as d
from analyze import certificate,summary

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'


def fit():
    trees = {}
    for seed in d.SEEDS:
        a = d.table(np.load(DATA/f'shift{seed}.npz')['counts'])
        trees[seed] = {m:d.solver.fit(*a,m)[1] for m in d.METHODS}
    with (DATA/'retuned.json').open('x') as f:
        json.dump(trees,f,indent=1)
        f.write('\n')


def collect():
    assert (DATA/'retuned.json').is_file()
    for seed in d.SEEDS:
        sample = d.worker.sample(d.weights(DATA,seed),seed+4,d.TEST,2.2)
        with (DATA/f'retest{seed}.npz').open('xb') as fp:
            np.savez_compressed(fp,counts=d.encode(*sample))


def analysis():
    hist = [np.load(DATA/f'retest{s}.npz')['counts'] for s in d.SEEDS]
    old = json.loads((DATA/'plans.json').read_text())
    new = json.loads((DATA/'retuned.json').read_text())
    plans = [new[str(s)] for s in d.SEEDS]
    rows = []
    for h,s,p in zip(hist,d.SEEDS,plans,strict=True):
        rows.append(summary(h,dict(p,original=old[str(s)]['adaptive'],
                                   original_calendar=old[str(s)]['calendar'])))
    means = {m:{name:np.mean([r[m][name] for r in rows]) for name in ('gap','net')}
             for m in rows[0]}
    logs = certificate(hist,plans,0.)
    return {'pooled':means,'logs':logs,'log_total':sum(logs),'rows':rows}


if __name__=='__main__':
    if sys.argv[1]=='fit':
        fit()
    elif sys.argv[1]=='collect':
        collect()
    else:
        (ROOT/'retest.json').write_text(json.dumps(analysis(),indent=2)+'\n')
