import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import tempfile
import zipfile
from worker import Worker

STOPS=[0,2,4,6,8,50]
DIGEST='5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf'


def get_prior(z):
    counts=defaultdict(Counter)
    for path in sorted(z.namelist()):
        if '/train/' not in path: continue
        for cmd in json.loads(z.read(path))['walkthrough']:
            if cmd.startswith('take '):
                counts[cmd.split()[1]][cmd.split()[-2]]+=1
    return dict(counts)


def run(args):
    path,raw,prior=args
    import textworld
    import fast_downward
    from functools import lru_cache
    if not hasattr(fast_downward.pddl2sas,'cache_info'):
        fast_downward.pddl2sas=lru_cache(2)(fast_downward.pddl2sas)
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'game.tw-pddl'
        file.write_bytes(raw)
        env=textworld.start(str(file),request_infos=textworld.EnvInfos(won=True,admissible_commands=True),wrappers=[AlfredDemangler])
        traces={}
        first=env.reset()
        root=(first.feedback,first.admissible_commands,False)
        cache={():root}
        live=()
        for k in reversed(STOPS):
            if traces and traces[50]['won'] and len(traces[50]['actions'])<=k:
                traces[k]=traces[50]
                continue
            text,cmds,_=root
            w=Worker(text,cmds,prior)
            if k==50:
                features=[]
                intro=text
                events=[]
            actions=[]
            done=False
            for t in range(50):
                if k==50 and t in STOPS:
                    features.append(w.features())
                a=w.act(cmds,t>=k)
                assert a in cmds,(a,cmds)
                actions.append(a)
                key=tuple(actions)
                if key not in cache:
                    if live!=key[:-1]:
                        env.reset()
                        for j,prev in enumerate(key[:-1]):
                            state,_,done=env.step(prev)
                            assert (state.feedback,state.admissible_commands,done)==cache[key[:j+1]]
                    state,_,done=env.step(a)
                    cache[key]=(state.feedback,state.admissible_commands,done)
                    live=key
                text,cmds,done=cache[key]
                w.observe(a,text)
                if k==50: events.append(text)
                if done: break
            traces[k]=dict(actions=actions,won=bool(done))
            if k!=50: assert actions[:k]==traces[50]['actions'][:k]
        env.close()
    return dict(key=path.split('/')[2]+'/'+path.split('/')[3],intro=intro,events=events,
                task=w.task,features=features,traces=traces)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('split',choices=['train','valid_seen','valid_unseen'])
    p.add_argument('out')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    assert hashlib.sha256(Path(args.source).read_bytes()).hexdigest()==DIGEST
    z=zipfile.ZipFile(args.source)
    prior=get_prior(z)
    names=sorted(k for k in z.namelist() if '/'+args.split+'/' in k and 'Sliced' not in k and 'movable' not in k and k.endswith('tw-pddl'))
    if args.split=='train':
        import random
        random.Random(2301).shuffle(names)
    if args.limit: names=names[:args.limit]
    records=[(k,z.read(k),prior) for k in names]
    with ProcessPoolExecutor(args.jobs) as pool,open(args.out,'w') as f:
        for i,r in enumerate(pool.map(run,records)):
            print(json.dumps(r),file=f,flush=True)
            print(i,r['task'],[len(v['actions']) if v['won'] else None for v in r['traces'].values()],flush=True)


if __name__=='__main__': main()
