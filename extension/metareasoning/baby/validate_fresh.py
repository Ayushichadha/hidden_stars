"""Run after installing the optional MiniGrid environment."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT / 'inputs'))
from collect import gym, LEVELS, record

with np.load(ROOT/'heldout.npz') as data:
    for j,l in enumerate(LEVELS):
        env = gym.make(l)
        for i in [0,199,399,599,799]:
            result = record(env,75000+100000*j+i)
            for arr,k in zip(result,('y','x','a')):
                np.testing.assert_array_equal(arr,data[k][j,i])
        env.close()
print('Passed 120 fresh trajectory replays.')
