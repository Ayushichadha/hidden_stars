"""Paired local evaluations for two native EinsteinArena objectives. Python 3.12."""
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BOARD = 'no-three-in-line-75'
MATRIX = 'spencer-discrepancy'
TASKS = [BOARD, MATRIX]
HASHES = {
    BOARD:'9e016d7f19c40247ea1e5933aa7afb7ede60fd3acbb12629fe876a0c60178f5a',
    MATRIX:'c14bb8b473cbed94f5605996a0082a1b998d398210d028e7fc4c1234f71db883',
}
SIGNS = np.array([(1,) + s for s in itertools.product([-1,1],repeat=9)],dtype=np.int16).T


def score(a):
    # X and -X have identical absolute discrepancy.
    d = abs(a @ SIGNS).max(axis=0)
    best = int(d.min())
    return best, -int(np.count_nonzero(d == best))


def slope(x,y):
    g=math.gcd(x,y)
    return x//g,y//g


SLOPES={(x,y):slope(x,y) for x in range(-74,75) for y in range(-74,75)
        if x>0 or (x==0 and y>0)}


def fill(points,keep=()):
    result=list(keep)
    for n in points:
        x,y=divmod(n,75)
        slopes=set()
        for u,v in result:
            dx,dy=u-x,v-y
            if dx==dy==0:
                break
            direction=SLOPES[(dx,dy) if dx>0 or (dx==0 and dy>0) else (-dx,-dy)]
            if direction in slopes:
                break
            slopes.add(direction)
        else:
            result.append((x,y))
    return result


def simulate(task, idx):
    seed=33000000+10000*TASKS.index(task)+idx
    rng=random.Random(seed)
    board=task==BOARD
    if board:
        tape=[rng.sample(range(75*75),120) for _ in range(9)]
        repair=[rng.getrandbits(64) for _ in range(9)]
        initial=fill(tape[0])
    else:
        tape=[np.array(rng.choices([-1,1],k=100),dtype=np.int16).reshape(10,10) for _ in range(9)]
        repair=[rng.randrange(100) for _ in range(9)]
        initial=tape[0]
    schedules=[]
    for clock in range(5):
        incumbent=initial
        value=(len(initial),len(initial)) if board else score(initial)
        trace=[]
        for t in range(4):
            trace.append(value)
            for j in [1+2*t,2+2*t]:
                if board:
                    keep=()
                    if t>=clock:
                        keep=random.Random(repair[j]).sample(incumbent,len(incumbent)//2)
                    proposal=fill(tape[j],keep)
                    metric=len(proposal),len(proposal)
                else:
                    proposal=tape[j]
                    if t>=clock:
                        proposal=incumbent.copy()
                        proposal.flat[repair[j]]*=-1
                    metric=score(proposal)
                if metric>value:
                    value,incumbent=metric,proposal
        sol={'points':[list(p) for p in incumbent]} if board else {'matrix':incumbent.tolist()}
        schedules.append(dict(prefix=trace,terminal=value,solution=sol))
    for k,plan in enumerate(schedules):
        assert plan['prefix'][:k+1]==schedules[-1]['prefix'][:k+1]
    return {'seed':seed,'schedules':schedules}


def official(task,repo):
    # Execute only the two reviewed Python functions whose exact digests are above.
    path=repo/'web/src/lib/problems'/(task+'.ts')
    block=re.search(r'verifier: `([^`]+)`',path.read_text()).group(1)
    if hashlib.sha256(block.encode()).hexdigest()!=HASHES[task]:
        raise ValueError("Unexpected verifier. Check the repository revision.")
    ns={}
    exec(compile(block,str(path),'exec'),ns)
    return ns['evaluate']


def check(task,data,repo):
    evaluate=official(task,repo)
    count=0
    for part in data.values():
        for row in part:
            for action in row['schedules']:
                v=evaluate(action['solution'])
                assert v==action['terminal'][0]/(1 if task==BOARD else math.sqrt(10))
                count+=1
    return count


def arrays(data):
    x=np.array([[v[1] for v in r['schedules'][-1]['prefix']] for r in data])
    y=np.array([[q['terminal'][0] for q in r['schedules']] for r in data])
    return x,y


def act(x,rule):
    if len(rule)==1:
        return np.full(len(x),rule[0],dtype=int)
    if len(rule)==3:
        threshold,below,above=rule
        return np.where(x[:,0]>=threshold,above,below)
    assert rule[0]=='live'
    hit=x>=rule[1]
    return np.where(hit.any(1),hit.argmax(1),4)


def analyze(task,data):
    x,y=arrays(data['tune'])
    thresholds=sorted(set(x.ravel().tolist()))+[int(x.max())+1]
    specs={'clock':[(k,) for k in range(5)],
           'initial':list(itertools.product(thresholds,range(5),range(5))),
           'live':[('live',u) for u in thresholds]}
    rules={k:max(space,key=lambda r:y[np.arange(len(x)),act(x,r)].sum()) for k,space in specs.items()}
    x,y=arrays(data['test'])
    n=len(y)
    choices={k:act(x,r) for k,r in rules.items()}
    values={k:y[np.arange(n),a] for k,a in choices.items()}
    scale=1 if task==BOARD else math.sqrt(10)
    draws=np.random.default_rng(20271215).integers(0,n,(10000,n))
    diffs={}
    for k in ['clock','initial']:
        d=(values['live']-values[k])/scale
        diffs[k]=dict(gain=d.mean(),interval=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist(),
                      wins=int((d>0).sum()),losses=int((d<0).sum()),changed=int((choices['live']!=choices[k]).sum()))
    stats=dict(rules=rules,clock_means=(y.mean(axis=0)/scale).tolist(),
               rates={k:v.mean()/scale for k,v in values.items()},oracle=y.max(axis=1).mean()/scale,
               timings={k:np.bincount(a,minlength=5).tolist() for k,a in choices.items()},live_minus=diffs)
    return stats,[dict(seed=r['seed'],**{k:int(a[i]) for k,a in choices.items()}) for i,r in enumerate(data['test'])]


def main(repo):
    result={}
    for task in TASKS:
        data={s:[simulate(task,i) for i in group] for s,group in
              [('tune',range(96)),('test',range(1000,1256))]}
        ncheck=check(task,data,repo)
        stats,choices=analyze(task,data)
        result[task]=dict(verified=ncheck,**stats)
        evidence=json.dumps(dict(data=data,choices=choices),separators=(',',':')).encode()
        (HERE/(task+'.json.gz')).write_bytes(gzip.compress(evidence,mtime=0))
        print(task,result[task],flush=True)
    (HERE/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=='__main__':
    main(Path(sys.argv[1]))
