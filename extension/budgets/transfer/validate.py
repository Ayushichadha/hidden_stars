"""Optional simulator replay of every archived action, reset and selection."""
import argparse
import os
from pathlib import Path

import gymnasium as gym

from analyze import read
from navigate import ROOT, LEVELS, episode, search


def validate(folder, full=False):
    for level, name in enumerate(LEVELS):
        env = gym.make(name)
        for row in read(folder, 'search')[1]:
            if row['level'] != level or (not full and row['block'] != 0):
                continue
            actual = search(level, row['block'], row['method'], lambda s,p: episode(env,s,p))
            assert all(row[k] == v for k,v in actual.items())
        for row in read(folder, 'holdout')[1]:
            if row['level'] != level:
                continue
            for p,seed,score,actions in row['log'][::(1 if full else 100)]:
                assert episode(env,seed,p) == (score,actions)
        env.close()
        print(name, 'ok')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('path',nargs='?',type=Path,default=ROOT/'raw')
    args = parser.parse_args()
    if 'BABYAI_DONE_ACTIONS' in os.environ:
        raise ValueError('Unset BABYAI_DONE_ACTIONS')
    validate(args.path,args.full)
