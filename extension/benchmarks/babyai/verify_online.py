"""Direct learned-controller evaluation, without counterfactual lookups until scoring."""
import csv
from contextlib import redirect_stdout
import io
import gymnasium as gym
import numpy as np
from worker import Observer
from collect import LEVELS, LIMIT, CLOCKS
from analyze import train


def evaluate(env, seed, models):
    with redirect_stdout(io.StringIO()):
        obs,_ = env.reset(seed=seed)
    worker = Observer(obs)
    choice = LIMIT
    actions = np.full(LIMIT,-1)
    for t in range(LIMIT):
        plans = worker.plans()
        if choice==LIMIT and t%8==0:
            pred = models[t//8].predict([worker.features(plans)])
            if pred.max()<=0:
                choice = t
        a = worker.action(plans,t>=choice)
        actions[t] = a
        obs,reward,done,truncated,_ = env.step(a)
        if done or truncated:
            return int(reward>0),choice,actions
        worker.move(a,obs)
    return 0,choice,actions


def main():
    fit = np.load('train.npz')
    test = np.load('test.npz')
    with open('decisions.csv') as f:
        rows=list(csv.DictReader(f))
    for j,level in enumerate(LEVELS):
        env=gym.make(level)
        models=train(fit['x'][j],fit['y'][j],j)
        count=0
        for i in range(500):
            seed = 50000+100000*j+i
            success,k,actions=evaluate(env,seed,models)
            expected=rows[j*500+i]
            assert expected['level']==level and int(expected['seed'])==seed
            assert k==int(expected['learned']) and success==int(expected['y'+str(k)])
            np.testing.assert_array_equal(actions,test['a'][j,i,CLOCKS.index(k)])
            count+=success
        env.close()
        print(level,count,'/ 500, all actions, decisions and outcomes match.',flush=True)


if __name__=='__main__':
    main()
