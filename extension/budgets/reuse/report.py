"""Replay every policy using its own requests, then score the frozen selections."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from study import ROOT, METHODS, REPS, HOLDOUT, jobs, lab, choose


def load():
    with gzip.open(ROOT/'data/runs.jsonl.gz','rt') as f:
        data = [json.loads(s) for s in f]
    y = np.load(ROOT/'data/holdout.npz')['scores']
    assert y.shape == (len(data),HOLDOUT,16)
    return data,y


def replay():
    data,y = load()
    scales = {i:lab.fit(i)[1][0].mean() for i in lab.loop.TASKS}
    rows = []
    for job,rec,test in zip(jobs(),data,y,strict=True):
        i,age,seed = job
        assert (rec['task'],rec['age'],rec['seed'])==job
        values = {(p,off):g for p,off,g in rec['gains']}
        for method in METHODS:
            chosen,logs = choose(method,lambda p,o:values[p,o])
            assert [chosen,logs]==rec['methods'][method]
            arms = ''.join(row['arm'] for row in logs)
            ids = [tuple(pair) for row in logs for pair in row['ids']]
            assert len(set(ids))==len(ids)==32
            assert all(0<=o<1024 for _,o in ids)
            best = max(values[k] for k in ids)
            gain = test[:,chosen].mean()
            rows.append(dict(task=i,age=age,seed=seed,method=method,arms=arms,
                             program=chosen,starts=len(set(o for _,o in ids)),
                             native=gain,normalized=gain/scales[i],best=best/scales[i]))
    return rows


def summarize(rows):
    arrays = {field:np.array([r[field] for r in rows]).reshape(-1,len(METHODS))
              for field in ('normalized','best','starts','program','arms')}
    a = METHODS.index('adaptive')
    z = arrays['normalized']
    diff = z[:,a]-z[:,0]
    x = diff.reshape(-1,REPS)
    rng = np.random.default_rng(790900000)
    boot = [np.take_along_axis(x[None,:,:],rng.integers(REPS,size=(500,*x.shape)),axis=2)
            .mean((1,2)) for _ in range(40)]
    summary = {m:{f:float(arrays[f][:,j].mean()) for f in ('normalized','best','starts')}
               for j,m in enumerate(METHODS)}
    paths = {s:int((arrays['arms'][:,a]==s).sum()) for s in np.unique(arrays['arms'][:,a])}
    return dict(means=summary,paths=paths,changed=int((arrays['program'][:,a]!=arrays['program'][:,0]).sum()),
                wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                gain=float(diff.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
                per_task={str(k):float(v) for k,v in zip(lab.loop.TASKS,diff.reshape(8,-1).mean(1))})


if __name__=='__main__':
    rows = replay()
    with (ROOT/'outcomes.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (ROOT/'summary.json').write_text(json.dumps(summarize(rows),indent=2)+'\n')
