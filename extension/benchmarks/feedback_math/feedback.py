"""Paired online-vs-initial study. Requires sibling math/run_math.py."""
from pathlib import Path
from itertools import product
import gzip, hashlib, json, random, sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'math'))
from run_math import WIDTH, tables, refill, simulate, verify

TASKS = {'cap5':(29000000,37),'cycle7':(29010000,28)}
N = 4096
PAIRS = list(product(range(6),repeat=2))


def sha(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def write(name,obj):
    data = (json.dumps(obj,indent=2)+'\n').encode()
    if name.endswith('.gz'):
        data = gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0)
    with (ROOT/name).open('xb') as f:
        f.write(data)


def read(name):
    data = (ROOT/name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith('.gz') else data)


def decide(task,tab,seed,threshold):
    rng = random.Random(seed)
    ids = list(range(len(tab[0])))
    def proposal():
        return len(refill(task,tab,rng.sample(ids,len(ids))))
    best = proposal()
    bit = int(best>=threshold)
    for t in range(5):
        if best>=threshold:
            return [seed,bit,t]
        if t<4:
            best = max(best,*(proposal() for _ in range(WIDTH)))
    return [seed,bit,5]


def seal():
    write('inputs.json',{n:sha(n) for n in ['protocol.md','feedback.py','../math/run_math.py']})
    records = {}
    for task,(start,h) in TASKS.items():
        tab = tables(task)
        records[task] = [decide(task,tab,i,h) for i in range(start,start+N)]
    write('actions.json.gz',records)
    write('seal.json',{n:sha(n) for n in ['inputs.json','actions.json.gz']})


def check_manifest():
    for name in ['inputs.json','seal.json']:
        for n,d in read(name).items():
            if sha(n)!=d:
                raise ValueError(n)


def collect():
    check_manifest()
    for task,(start,h) in TASKS.items():
        tab = tables(task)
        rows = [simulate(task,tab,s) for s in range(start,start+N)]
        write(task+'.json.gz',rows)
        print('Collected',task,flush=True)


def audit(task):
    start,h = TASKS[task]
    rows = read(task+'.json.gz')
    actions = read('actions.json.gz')[task]
    if len(rows)!=N or len(actions)!=N:
        raise ValueError('Missing seed')
    scores = []
    for i,(r,a) in enumerate(zip(rows,actions)):
        t = next((t for t,p in enumerate(r['prefix']) if p[1]>=h),5)
        if a!=[start+i,int(r['prefix'][0][1]>=h),t] or r['seed']!=start+i or len(r['solutions'])!=6:
            raise ValueError('Replay mismatch')
        scores.append([verify(task,s) for s in r['solutions']])
    return np.array(scores),np.array(actions)[:,1],np.array(actions)[:,2]


def paired(y,bit,t):
    online = y[np.arange(len(y)),t]
    routing = y[np.arange(len(y))[:,None],np.array(PAIRS).T[bit]]
    return online,online[:,None]-routing


def bootstrap(d,rng,draws=10000):
    rows,counts = np.unique(d,return_counts=True,axis=0)
    n = len(d)
    weights = rng.multinomial(n,counts/n,size=draws)
    return ((weights@rows)/n-d.mean(0)).max(axis=1)


def counts(d):
    return dict(wins=int(sum(d>0)),ties=int(sum(d==0)),losses=int(sum(d<0)),
                fraction_won=float(np.mean(d>0)))


def analyze():
    check_manifest()
    rng = np.random.default_rng(290073)
    maxima,results = [],{}
    for task in TASKS:
        y,b,t = audit(task)
        v,d = paired(y,b,t)
        maxima.append(bootstrap(d,rng))
        g = d.mean(0)
        j = int(g.argmin())
        results[task] = dict(mean=float(v.mean()),clocks=y.mean(0).tolist(),
            online_counts=np.bincount(t,minlength=6).tolist(),initial_met=int(sum(b)),
            checked=int(y.size),versus_never=counts(v-y[:,5]),
            min_gain=float(g[j]),best_pair=PAIRS[j],best_mean=float(v.mean()-g[j]),
            versus_best=counts(d[:,j]),best_vs_never=counts(v-d[:,j]-y[:,5]),
            rules=[dict(pair=p,gain=float(a),mean=float(v.mean()-a)) for p,a in zip(PAIRS,g)])
        print(task,{k:v for k,v in results[task].items() if k!='rules'},flush=True)
    width = float(np.quantile(np.maximum(*maxima),.95))
    for r in results.values():
        r['lower'] = r['min_gain']-width
        for rule in r['rules']:
            rule['lower'] = rule['gain']-width
    return dict(width=width,tasks=results)


if __name__ == '__main__':
    seal()
    collect()
    report = analyze()
    print('Joint width',report['width'])
    write('summary.json',report)
