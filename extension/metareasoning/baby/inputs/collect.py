"""Regenerate matched outcomes by replaying from the exact public reset seed."""
import argparse
from contextlib import redirect_stdout
import io
import time
import gymnasium as gym
import numpy as np
from worker import Observer
LEVELS=['BabyAI-'+s+'-v0' for s in ('GoToObjMazeS4','GoToObjMazeS6','GoToOpen','GoTo')]
LIMIT=40
CLOCKS=[0,8,16,24,32,40]


def run(env,seed,k):
    with redirect_stdout(io.StringIO()):
        obs,_=env.reset(seed=seed)
    worker=Observer(obs)
    features=np.full((len(CLOCKS)-1,14),-1)
    actions=np.full(LIMIT,-1)
    for t in range(LIMIT):
        plans=worker.plans()
        if t%8==0 and t<=k:
            features[t//8]=worker.features(plans)
        a=worker.action(plans,t>=k)
        actions[t]=a
        obs,reward,done,truncated,_=env.step(a)
        if done or truncated:
            return int(reward>0),features,actions
        worker.move(a,obs)
    return 0,features,actions


def record(env,seed):
    rows=[run(env,seed,k) for k in CLOCKS]
    y,x,actions=zip(*rows)
    for i,k in enumerate(CLOCKS[:-1]):
        assert np.array_equal(actions[i][:k],actions[-1][:k])
        assert np.array_equal(x[i][:i+1],x[-1][:i+1])
    return np.array(y),x[-1],np.stack(actions)


def collect(start,n,output):
    t=time.time()
    raw=[]
    for j,level in enumerate(LEVELS):
        env=gym.make(level)
        rows=[record(env,seed) for seed in range(start+j*100000,start+j*100000+n)]
        env.close()
        raw.append(list(zip(*rows)))
        print(level,'clock rates',np.mean(raw[-1][0],axis=0),'seconds',round(time.time()-t,2),flush=True)
    y,x,a=[np.array(items,dtype=np.int16) for items in zip(*raw)]
    np.savez_compressed(output,y=y,x=x,a=a,start=start,n=n)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('start',type=int)
    parser.add_argument('n',type=int)
    parser.add_argument('output')
    args=parser.parse_args()
    collect(args.start,args.n,args.output)
