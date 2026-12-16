"""Noise-corrupted optical digits. Each source image remains in one split."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from design import worker, solver, table, encode, decode, BINS, STEP, CHARGE, utility, METHODS

ROOT = Path(__file__).resolve().parent
X,Y = load_digits(return_X_y=True)
X = X/16
SIGMA = 1.3


def learn():
    rng = np.random.default_rng(72910)
    n = 65536
    ids = rng.integers(900,size=n)
    length = rng.integers(1,7,size=(n,1))
    values = X[ids]*length + SIGMA*np.sqrt(length)*rng.standard_normal((n,64))
    model = MLPClassifier(hidden_layer_sizes=(64,),batch_size=256,max_iter=24,
                          random_state=72910,n_iter_no_change=4,tol=.001)
    model.fit(values,Y[ids])
    return [model.coefs_[0],model.intercepts_[0],model.coefs_[1],model.intercepts_[1]]


def records(weights,ids,seed,reps):
    rng = np.random.default_rng(seed)
    for i in ids:
        v = X[i]+SIGMA*rng.standard_normal((reps,6,64))
        p,c = worker.predict(weights,v.cumsum(1).reshape(-1,64))
        x = np.digitize(c.reshape(reps,6)[:,:5],BINS)
        yield x,(p.reshape(reps,6)==Y[i]).astype(int)


def train():
    import json
    weights = learn()
    x,y = map(np.vstack,zip(*records(weights,range(900,1200),72911,512)))
    output = {}
    for price in [CHARGE,.005]:
        a = solver.aggregate(x,y,4,STEP,price)
        output[str(price)] = {m:solver.fit(*a,m)[1] for m in METHODS}
    with (ROOT/'data/digit_weights.npz').open('xb') as f:
        np.savez_compressed(f,*weights,x=x,y=y)
    with (ROOT/'data/digit_plans.json').open('x') as f:
        json.dump(output,f,indent=1)
        f.write('\n')


def evaluate():
    import json
    data = np.load(ROOT/'data/digit_weights.npz')
    w = [data['arr_'+str(i)] for i in range(4)]
    plans = json.loads((ROOT/'data/digit_plans.json').read_text())
    x,y = map(np.vstack,zip(*records(w,range(1200,1797),72912,512)))
    with (ROOT/'data/digit_test.npz').open('xb') as f:
        np.savez_compressed(f,x=x,y=y)


def analyze():
    import json
    plans = json.loads((ROOT/'data/digit_plans.json').read_text())
    data = np.load(ROOT/'data/digit_test.npz')
    x,y = data['x'],data['y']
    assert len(y)==597*512
    original = json.loads((ROOT/'data/plans.json').read_text())['846100']['adaptive']
    out = {}
    for key,rules in plans.items():
        price = float(key)
        methods = dict(rules,transferred=original)
        table = solver.aggregate(x,y,4,STEP,price)
        methods['retrospective'] = solver.fit(*table,'calendar')[1]
        scores = {}
        report = {}
        for name,p in methods.items():
            t,q,_ = solver.run(p,x)
            correct = y[np.arange(len(y)),t]
            scores[name] = (correct-STEP*t-price*q).reshape(597,512).mean(1)
            report[name] = dict(net=float(scores[name].mean()),acc=float(correct.mean()),reads=float(q.mean()))
        delta = scores['adaptive']-scores['calendar']
        rng = np.random.default_rng(72913)
        draws = [rng.choice(delta,size=(1000,597)).mean(1) for _ in range(20)]
        out[key] = dict(report=report,delta=float(delta.mean()),
                        interval=np.quantile(np.hstack(draws),[.025,.975]).tolist())
    return out


if __name__=='__main__':
    import json
    import sys
    if sys.argv[1]=='fit':
        train()
    elif sys.argv[1]=='test':
        evaluate()
        (ROOT/'digits.json').write_text(json.dumps(analyze(),indent=2)+'\n')
