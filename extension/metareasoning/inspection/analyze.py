"""Exact histogram-based replay and conservative evidence against all calendars."""
import json
import math
import numpy as np
from design import ROOT,SEEDS,METHODS,STAKE,table,decode,utility,solver


def summary(hist,plans):
    x,y,m = decode(hist)
    n = int(m.sum())
    dataset = table(hist)
    policies = dict(plans)
    best,policies['retrospective'] = solver.fit(*dataset,'calendar')
    ref_t,ref_q,_ = solver.run(plans['adaptive'],x)
    ref_y = y[np.arange(len(x)),ref_t]
    ref = utility(y,ref_t,ref_q)
    results = {}
    for key,p in policies.items():
        t,q,masks = solver.run(p,x)
        r = utility(y,t,q)
        response = y[np.arange(len(x)),t]
        delta = ref-r
        gap = float(m@delta/n)
        results[key] = dict(correct=int(m@response),n=n,extra_rounds=int(m@t),
                            reads=int(m@q),net=float(m@r/n),gap=gap,
                            terminal_change=int(m@(ref_t!=t)),
                            rescues=int(m@(ref_y>response)),losses=int(m@(ref_y<response)),
                            variance=float(m@((delta-gap)**2)/(n-1)),
                            counts=[int(m@(t==i)) for i in range(6)],
                            path_counts=[int(m@(masks==i)) for i in range(16)])
    assert abs(best/n-results['retrospective']['net'])<1e-9
    return results


def certificate(samples,plans,margin):
    return [-solver.fit(*table(h,STAKE,p['adaptive'],margin),'calendar')[0]
            for h,p in zip(samples,plans,strict=True)]


def analyze(directory):
    trees = json.loads((directory/'plans.json').read_text())
    plans = [trees[str(seed)] for seed in SEEDS]
    out = {}
    for name in ('primary','shift'):
        samples = [np.load(directory/f'{name}{s}.npz')['counts'] for s in SEEDS]
        rows = [summary(h,p) for h,p in zip(samples,plans,strict=True)]
        pooled = {}
        for method in (*METHODS,'retrospective'):
            vs = [r[method] for r in rows]
            n = sum(v['n'] for v in vs)
            avg = {k:sum(v[k] for v in vs)/n for k in ('correct','reads','extra_rounds')}
            for k in ('net','gap'):
                avg[k] = sum(v[k]*v['n'] for v in vs)/n
            for k in ('terminal_change','rescues','losses'):
                avg[k] = sum(v[k] for v in vs)
            if method != 'retrospective':
                e = 1.96*math.sqrt(sum(v['n']*v['variance'] for v in vs))/n
                avg['nominal95'] = [avg['gap']-e,avg['gap']+e]
            pooled[method] = avg
            print(name,method,avg)
        out[name] = dict(pooled=pooled,by_worker=rows)
        if name=='primary':
            stats = certificate(samples,plans,0.)
            print('log wealth',stats,sum(stats),flush=True)
            lo,hi = -.05,.05
            for _ in range(22):
                mid = (lo+hi)/2
                if sum(certificate(samples,plans,mid)) >= math.log(20):
                    lo = mid
                else:
                    hi = mid
            out['test'] = dict(logs=stats,log_total=sum(stats),lower=lo,upper_bracket=hi)
            print('lower',lo,flush=True)
    return out


if __name__ == '__main__':
    result = analyze(ROOT/'data')
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
