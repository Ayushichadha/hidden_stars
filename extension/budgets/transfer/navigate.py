"""Experimenters interacting with the public BabyAI observation interface."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import gymnasium as gym
import minigrid
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / 'metareasoning' / 'baby' / 'inputs'
sys.path.insert(0, str(SOURCE))
from collect import LEVELS, LIMIT
from worker import Observer

N, H = 24, 320
METHODS = ['uniform/shared', 'uniform/separate', 'halving/shared', 'halving/separate']


def preference(program, worker, plans, t):
    if program == 5:
        _, frontier, door = plans
        return bool(door and (not frontier or door[1] <= frontier[1]))
    return (False, True, t >= 16, t >= 32, worker.age >= 2, False,
            t // 4 % 2 == 1, worker.visits[worker.pos] >= 2)[program]


def episode(env, seed, program):
    with redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)
    worker = Observer(obs)
    path = []
    for t in range(LIMIT):
        plans = worker.plans()
        action = worker.action(plans, preference(program, worker, plans, t))
        path.append(str(int(action)))
        obs, reward, done, truncated, _ = env.step(action)
        if done or truncated:
            return int(reward > 0), ''.join(path)
        worker.move(action, obs)
    return 0, ''.join(path)


def assignment(level, block):
    rng = random.Random(98710 + 100 * level + block)
    return rng.sample(range(8), 8), rng.sample(range(8), 8), rng.sample(METHODS, 4)


def base(level):
    return 158000000 + 100000*level


def search(level, block, method, evaluate):
    priority, streams, _ = assignment(level, block)
    active = list(range(8))
    wins = [0] * 8
    log, stages = [], []
    previous = 0
    for end in ([3, 9, 21] if method.startswith('halving') else [9]):
        for p in active:
            stream = streams[p] if method.endswith('separate') else 0
            for i in range(previous, end):
                seed = base(level) + 1000*block + 100*stream + i
                win, actions = evaluate(seed, p)
                wins[p] += win
                log.append([p, seed, win, actions])
        ranked = sorted(active, key=lambda p: (-wins[p], priority.index(p)))
        stages.append(dict(n=end, ranking=[[p, wins[p]] for p in ranked]))
        active = ranked[:len(ranked)//2]
        previous = end
    p = ranked[0]
    return dict(level=level, block=block, method=method, stages=stages,
                program=p, apparent=wins[p]/previous, log=log)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(args):
    if 'BABYAI_DONE_ACTIONS' in os.environ:
        raise ValueError('Unset BABYAI_DONE_ACTIONS')
    os.sched_setaffinity(0, {args.core})
    out = args.out
    out.mkdir(exist_ok=True)
    if args.mode == 'holdout':
        assert digest(out/'search.jsonl') == (out/'sealed.txt').read_text().strip()
    with (out/(args.mode+'.jsonl')).open('x') as f:
        for l, name in enumerate(LEVELS):
            env = gym.make(name)
            for p in range(8):
                episode(env, base(l)+80000+p, p)
            jobs = [(b, m) for b in range(N) for m in assignment(l, b)[2]]
            if args.mode == 'holdout':
                jobs = [(p, None) for p in range(8)]
            for j, (b, m) in enumerate(jobs):
                begin = time.perf_counter_ns()
                cpu = time.process_time_ns()
                if m is None:
                    log = [[b, seed, *episode(env, seed, b)]
                           for seed in range(base(l)+50000, base(l)+50000+H)]
                    row = dict(level=l, program=b, log=log)
                else:
                    row = search(l, b, m, lambda seed, p: episode(env, seed, p))
                row['cpu_ns'] = time.process_time_ns()-cpu
                row['elapsed_ns'] = time.perf_counter_ns()-begin
                print(json.dumps(row, separators=(',', ':')), file=f, flush=True)
                if (j+1) % 8 == 0:
                    print(name, j+1, 'of', len(jobs), time.process_time(), flush=True)
            env.close()
    if args.mode == 'search':
        (out/'sealed.txt').write_text(digest(out/'search.jsonl')+'\n')
        sources = [ROOT/'protocol.md', ROOT/'navigate.py', SOURCE/'worker.py', SOURCE/'collect.py']
        meta = dict(hashes={p.name: digest(p) for p in sources}, python=platform.python_version(),
                    numpy=np.__version__, gym=gym.__version__, minigrid=minigrid.__version__,
                    cpu=next(s.split(':')[1].strip() for s in Path('/proc/cpuinfo')
                             .read_text().splitlines() if s.startswith('model name')),
                    core=args.core, levels=LEVELS)
        (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['search', 'holdout'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--core', type=int, default=2)
    run(parser.parse_args())
