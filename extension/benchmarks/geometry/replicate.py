"""Frozen-policy geometry validation on 1,000 additional starts per task."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import analyze as original

START, COUNT = 5000, 1000
NAMES = ("B.8 distance, 16 points in 2D", "B.8 distance, 14 points in 3D",
         "B.9 Heilbronn triangle, 11 points")
CLOCKS = (3, 3, 4)
THRESHOLDS = (8, 8, 4)


def freeze(task, old, archived):
    x, y = original.inputs(task, old)
    clock = int(y[480:660].mean(axis=0).argmax())
    candidates = [0, 1, 2, 4, 8, 16, 32, -1, -6]
    threshold = max(candidates, key=lambda r: y[np.arange(480,660),
                                               original.reactive(x[480:660],r)].sum())
    assert (clock, threshold) == (CLOCKS[task], THRESHOLDS[task])
    trees = original.fit(x[:480], y[:480], task)
    rows = archived[archived[:,0] == task]
    np.testing.assert_array_equal(rows[:,1], np.arange(660,1160))
    np.testing.assert_array_equal(rows[:,2], original.decide(x[660:],trees))
    np.testing.assert_array_equal(rows[:,3], original.reactive(x[660:],threshold))
    return clock, threshold, trees


def generate():
    src = Path('worker.cpp').read_text()
    loop = 'for(int id=0;id<1160;id++)'
    assert src.count(loop) == 1
    src = src.replace(loop, f'for(int id={START};id<{START+COUNT};id++)')
    with tempfile.TemporaryDirectory() as d:
        binary = d+'/geometry'
        subprocess.run(['g++','-std=c++17','-O3','-x','c++','-','-o',binary],
                       input=src.encode(),check=True)
        raw = subprocess.check_output([binary])
    records = {str(t):np.empty((COUNT,6,22+3*n), dtype=np.int32)
               for t,n in enumerate((16,14,11))}
    keys = set()
    for line in raw.splitlines():
        t, i, k, *data = map(int,line.split())
        assert START <= i < START + COUNT and 0 <= k <= 5 and (t,i,k) not in keys
        keys.add((t,i,k))
        records[str(t)][i-START,k] = data
    assert len(keys) == 3*6*COUNT
    np.savez_compressed('fresh_constructions.npz', **records)


def paired(y, baseline, draws):
    d = y-baseline
    dist = d[draws].mean(axis=1)
    return dict(mean=y.mean(), gain=d.mean(), wins=int((d>0).sum()), losses=int((d<0).sum()),
                gross_gain=d[d>0].sum()/len(d), gross_loss=-d[d<0].sum()/len(d),
                blocks=d.reshape(5,-1).mean(axis=1).tolist(),
                ci=np.quantile(dist, [.025,.975]).tolist(),
                ci_bonferroni=np.quantile(dist,[.025/3,1-.025/3]).tolist())


def evaluate(task, frozen, data):
    clock, threshold, trees = frozen
    x, y = original.inputs(task, data)
    assert np.isfinite(y).all() and (y>0).all()
    rows = np.arange(len(y))
    actions = dict(clock=np.full(len(rows),clock), trees=original.decide(x,trees),
                   reactive=original.reactive(x,threshold), oracle=y.argmax(axis=1))
    values = {name:y[rows,k] for name,k in actions.items()}
    draws = np.random.default_rng(5530+task).integers(0,len(y),size=(10000,len(y)),dtype=np.int32)
    # Common resampling indices for all comparisons on a task.
    report = dict(task=NAMES[task], clock=clock, threshold=threshold, means=y.mean(0).tolist(),
                  maximum=y.max(), counts={k:np.bincount(v,minlength=6).tolist() for k,v in actions.items()})
    for name in ('trees','reactive','oracle'):
        report[name] = paired(values[name],values['clock'],draws)
    report['trees_vs_reactive'] = paired(values['trees'],values['reactive'],draws)
    if task < 2:
        ratios = {k:1/np.sqrt(v) for k,v in values.items()}
        report['mean_distance_ratios'] = {k:v.mean() for k,v in ratios.items()}
        report['clock_minus_tree_ratio'] = paired(-ratios['trees'],-ratios['clock'],draws)
        del report['clock_minus_tree_ratio']['mean']
    choices = np.column_stack([np.full(len(y),task),rows+START,*actions.values()])
    return report,choices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regenerate', action='store_true')
    args = p.parse_args()
    subprocess.run(['sha256sum','-c','replication.sha256'],check=True)
    archived = np.loadtxt('choices.csv',delimiter=',',skiprows=1,dtype=int)
    with np.load('constructions.npz') as old:
        policies = [freeze(t,old[str(t)],archived) for t in range(3)]
    if args.regenerate:
        generate()
    with np.load('fresh_constructions.npz') as data:
        result = [evaluate(t,policies[t],data[str(t)]) for t in range(3)]
    np.savetxt('fresh_choices.csv', np.vstack([r for _,r in result]),fmt='%d',delimiter=',',
               header='task,id,clock,trees,reactive,oracle',comments='')
    Path('fresh_results.json').write_text(json.dumps({i:v for i,(v,_) in enumerate(result)},
                                                    indent=2,allow_nan=False)+'\n')
    for rec,_ in result:
        print(rec['task'], rec['means'][rec['clock']], rec['trees']['gain'],rec['trees']['ci'])


if __name__ == '__main__':
    main()
