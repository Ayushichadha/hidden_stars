"""Pairwise controls and simultaneous conservative intervals across clocks."""
from run_math import ROOT, TASKS, take
import numpy as np
import gzip, json


def compare(task):
    rows = json.loads(gzip.decompress((ROOT/(task+'.json.gz')).read_bytes()))['test']
    y = np.array([[len(s) for s in r['solutions']] for r in rows])
    n = len(y)
    scores = {k:take(y,np.array([r['choices'][k] for r in rows])) for k in ('fixed','reactive','learned')}
    diff = scores['reactive']-scores['learned']
    draws = np.random.default_rng(221).integers(n,size=(20000,n))
    result = dict(reactive_minus_learned=float(diff.mean()),
                  ci=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    for k in ['reactive','learned']:
        d = scores[k][:,None]-y
        means = d.mean(0)
        boots = np.array([v[draws].mean(1) for v in d.T])
        # Joint across six clocks, conditional on the trained controller.
        width = np.quantile(np.abs(boots-means[:,None]).max(0),.95)
        result[k] = dict(min_gain=float(means.min()),simultaneous_width=float(width))
    return result


if __name__ == '__main__':
    (ROOT/'compare.json').write_text(json.dumps({k:compare(k) for k in TASKS},indent=2)+'\n')
