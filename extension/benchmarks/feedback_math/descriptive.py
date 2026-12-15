"""Descriptive checks of wins against never and threshold attainment."""
from feedback import TASKS, PAIRS, ROOT, counts, paired, read
import json
import numpy as np


def describe(task):
    rows = read(task+'.json.gz')
    _,h = TASKS[task]
    y = np.array([[len(r) for r in s['solutions']] for s in rows])
    _,b,t = np.array(read('actions.json.gz')[task]).T
    v,d = paired(y,b,t)
    best = int(d.mean(0).argmin())
    m = v-d[:,best]
    return dict(terminal_at_threshold={k:float(np.mean(a>=h))
                                       for k,a in [('online',v),('best_initial',m),('never',y[:,5])]},
                versus_never={k:counts(a-y[:,5]) for k,a in [('online',v),('best_initial',m)]},
                strata=[dict(bit=i,n=int(sum(b==i)),online=float(v[b==i].mean()),
                             clocks=y[b==i].mean(0).tolist()) for i in [0,1]])


if __name__=='__main__':
    (ROOT/'descriptive.json').write_text(json.dumps({k:describe(k) for k in TASKS},indent=2)+'\n')
