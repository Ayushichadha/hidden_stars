"""Post hoc sensitivity of the four-program result to the choice of programs."""
import csv
from itertools import combinations
import json

import numpy as np
from collect import HERE, SPECIALISTS, design


def scores():
    with (HERE/'tasks.csv').open() as f:
        scale = {int(r['task']):float(r['scale']) for r in csv.DictReader(f)}
    y = np.load(HERE/'test.npz')['values']
    gain = (y[:,:,1:]-y[:,:,:1])/np.array([scale[i] for i,_,_ in design()])[:,None,None]
    a, b = gain[:,:8].mean(1), gain[:,8:].mean(1)
    groups = np.array(list(combinations(range(16),4)))
    def evaluate(fit, test):
        leaders = np.argmax(fit[:,groups],axis=2)
        choices = groups[np.arange(len(groups)), leaders]
        return test[np.arange(len(test))[:,None], choices].mean(0)
    return groups, (evaluate(a,b)+evaluate(b,a))/2


def report():
    groups,v = scores()
    i = np.flatnonzero((groups==SPECIALISTS).all(1)).item()
    return dict(menus=len(v), specified=v[i], mean=v.mean(),
                quantiles=np.quantile(v,[.05,.50,.95]).tolist(),
                strictly_better=int((v>v[i]+1e-12).sum()),
                tied=int((abs(v-v[i])<=1e-12).sum()),
                both_extremes=v[(groups[:,0]==0) & (groups[:,-1]==15)].mean(),
                neither_extreme=v[(groups[:,0]!=0) & (groups[:,-1]!=15)].mean())


if __name__=='__main__':
    print(json.dumps(report(),indent=2))
