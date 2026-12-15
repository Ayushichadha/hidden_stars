"""Small independent paired trials on the complete numbered catalogue."""
from pathlib import Path
from importlib import import_module
from time import perf_counter
import json,math,csv,resource,statistics
import numpy as np

def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(str(type(x)))

def module(i):
    return import_module('probes%02d'%max(n for n in [1,14,27,41,55] if n<=i))
def screen(info):
    i=info['id']
    func=module(i).run
    trials=[]
    for seed in range(5):
        tick=perf_counter()
        row=func(i,seed)
        if i in (27,44):row['scope']='bound'
        elapsed=perf_counter()-tick
        row.update(seed=seed,ms=round(1000*elapsed,3))
        assert row['sense'] in ['max','min'] and row['scope'] in ['proxy','direct','bound']
        better=1 if row['sense']=='max' else -1
        for k in ['a','b']:
            assert math.isfinite(row[k]) and better*(row[k]-row['start'])>=-1e-10, (i,row)
        trials.append(row)
    x,y,z=np.array([[r[k] for r in trials] for k in ['start','a','b']])
    gap=better*(y-z)
    eps=1e-10*np.maximum(1,np.maximum(abs(y),abs(z)))
    a=int((gap>eps).sum())
    b=int((gap<-eps).sum())
    tier='proxy' if row['scope']=='proxy' else ('reversal' if a*b else 'one-sided' if a+b else 'tied')
    return dict(id=i,title=info['title'],tier=tier,scope=row['scope'],sense=row['sense'],
        mean_initial=x.mean(),mean_a=y.mean(),mean_b=z.mean(),a_wins=a,b_wins=b,ties=5-a-b,
        improved=int((np.maximum(better*(y-x),better*(z-x))>eps).sum()),
        median_ms=statistics.median(r['ms'] for r in trials),**{k:row[k] for k in ['objective','instance','moves','check','caveat']},
        source=info['url'],notebook=info['notebook'],trials=trials)

if __name__=='__main__':
    rows=[]
    for item in json.loads(Path('inventory.json').read_text()):
        row=screen(item)
        print(row['id'],row['tier'],row['a_wins'],row['b_wins'],row['median_ms'],flush=True)
        rows.append(row)
    assert len(rows)==67
    Path('screen.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False,default=clean,allow_nan=False)+'\n')
    with open('screen.csv','w',newline='') as f:
        w=csv.DictWriter(f,[k for k in rows[0] if k!='trials'],extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('Peak cumulative RSS (KiB)',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
