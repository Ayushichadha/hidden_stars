"""Run once from this directory. Source hashes and sealed choices precede results."""
from run_math import ROOT, TASKS, WIDTH, fit, tables, refill, simulate, evaluate, take
import hashlib, gzip, json, random
import numpy as np


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def write(name, value):
    data = (json.dumps(value, indent=2)+'\n').encode()
    if name.endswith('.gz'):
        data = gzip.compress(json.dumps(value,separators=(',',':')).encode(),mtime=0)
    with (ROOT/name).open('xb') as f:
        f.write(data)


def decide(tab,task,seed,model,threshold):
    rng = random.Random(seed)
    ids = list(range(len(tab[0])))
    best = refill(task,tab,rng.sample(ids,len(ids)))
    initial = prev = len(best)
    age = gain = 0
    reactive = learned = 5
    for t in range(5):
        if reactive == 5 and len(best) >= threshold:
            reactive = t
        if learned == 5:
            mu,sd,w,b = model[t]
            z = (np.array([initial,len(best),prev,age,gain])-mu)/sd
            if z@w+b > 0:
                learned = t
        if t==4 or (learned<5 and reactive<5):
            break
        gain = 0
        for _ in range(WIDTH):
            s = refill(task,tab,rng.sample(ids,len(ids)))
            age += 1
            prev = len(s)
            if prev > len(best):
                gain += prev-len(best)
                best = s
                age = 0
    return [seed,reactive,learned]


def seal():
    write('frozen.json',{n:digest(n) for n in ['run_math.py','replication.md','replicate.py',
          'summary.json','cap5.json.gz','cycle7.json.gz']})
    decisions = {}
    for k,task in enumerate(TASKS):
        train = json.loads(gzip.decompress((ROOT/(task+'.json.gz')).read_bytes()))['train']
        x = np.array([r['prefix'] for r in train],float)
        y = np.array([[len(v) for v in r['solutions']] for r in train])
        model = fit(x,y,1)
        tab = tables(task)
        decisions[task] = [decide(tab,task,28000000+10000*k+i,model,[37,28][k]) for i in range(2048)]
    write('sealed.json.gz',decisions)
    write('sealed_hash.json',{n:digest(n) for n in ['frozen.json','sealed.json.gz']})


def score(task):
    for manifest in ['frozen.json','sealed_hash.json']:
        for n,h in json.loads((ROOT/manifest).read_text()).items():
            if digest(n)!=h:
                raise ValueError(n)
    original = json.loads(gzip.decompress((ROOT/(task+'.json.gz')).read_bytes()))
    sealed = json.loads(gzip.decompress((ROOT/'sealed.json.gz').read_bytes()))[task]
    tab = tables(task)
    original['test'] = [simulate(task,tab,seed) for seed,_,_ in sealed]
    results = evaluate(task,original)
    if results['tuning']!=json.loads((ROOT/'summary.json').read_text())[task]['tuning']:
        raise ValueError('Original fit not reproduced')
    rows = original['test']
    if sealed != [[r['seed'],r['choices']['reactive'],r['choices']['learned']] for r in rows]:
        raise ValueError('Mismatch between online and matrix decisions')
    y = np.array([[len(s) for s in r['solutions']] for r in rows])
    draws = np.random.default_rng(2727).integers(len(y),size=(10000,len(y)))
    v = {k:take(y,np.array([r['choices'][k] for r in rows])) for k in ['fixed','reactive','learned']}
    for k in ['reactive','learned']:
        d = v[k][:,None]-y
        means = d.mean(0)
        boots = np.array([z[draws].mean(1) for z in d.T])
        results['test'][k].update(min_gain=float(means.min()),
            width=float(np.quantile(abs(boots-means[:,None]).max(0),.95)),
            bonferroni=np.quantile((v[k]-v['fixed'])[draws].mean(1),[.00625,.99375]).tolist())
    a = v['reactive']-v['learned']
    results['reactive_minus_learned'] = [float(a.mean()),np.quantile(a[draws].mean(1),[.025,.975]).tolist()]
    write(task+'_new.json.gz',rows)
    write(task+'_new.json',results)
    print(task,results['clocks'],results['test'],flush=True)


if __name__ == '__main__':
    seal()
    for task in TASKS:
        score(task)
