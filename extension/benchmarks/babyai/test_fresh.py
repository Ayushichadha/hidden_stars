"""Seed isolation, environment registration, public observations and replay checks.

These tests do not compute any policy comparisons or select any hyperparameters.
"""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np
from minigrid.envs.babyai.core.verifier import use_done_actions

from collect import LEVELS, CLOCKS, LIMIT, record
from worker import Observer

HERE = Path(__file__).resolve().parent
OFFSETS = {
    'pilot': (1000, 40), 'train': (5000, 480), 'tune': (10000, 180), 'test': (50000, 500),
    'fresh_fit': (15000, 2400), 'fresh_tune': (20000, 900), 'fresh_test': (60000, 2000),
}


class Fresh(unittest.TestCase):
    def test_all_seeds_disjoint(self):
        seen = set()
        for name, (start, size) in OFFSETS.items():
            with np.load(HERE / (name + '.npz')) as data:
                self.assertEqual((int(data['start']), int(data['n'])), (start, size))
            for j in range(4):
                seeds = set(range(start + 100000*j, start + 100000*j + size))
                self.assertTrue(seen.isdisjoint(seeds))
                seen.update(seeds)
        self.assertEqual(len(seen), 26000)

    def test_five_distinct_fit_tune_splits(self):
        for name, width in [('fresh_fit', 480), ('fresh_tune', 180)]:
            with np.load(HERE / (name + '.npz')) as data:
                ids = int(data['start']) + np.arange(int(data['n']))
                chunks = ids.reshape(5, width)
                self.assertTrue(np.all(chunks[:-1, -1] + 1 == chunks[1:, 0]))
                self.assertEqual(len(np.unique(chunks)), 5*width)

    def test_registration_and_public_observation(self):
        self.assertEqual(minigrid.__version__, '3.0.0')
        self.assertEqual(gym.__version__, '1.4.0')
        self.assertFalse(use_done_actions)
        kwargs = [{'room_size': 4, 'num_dists': 1}, {'room_size': 6, 'num_dists': 1},
                  {'doors_open': True}, {}]
        for j, level in enumerate(LEVELS):
            spec = gym.spec(level)
            self.assertEqual(spec.entry_point, 'minigrid.envs.babyai:GoTo')
            self.assertEqual(spec.kwargs, kwargs[j])
            env = gym.make(level)
            try:
                with redirect_stdout(io.StringIO()):
                    obs, _ = env.reset(seed=70000 + 100000*j)
                self.assertEqual(set(obs), {'image', 'direction', 'mission'})
                self.assertEqual(obs['image'].shape, (7,7,3))
                agent = Observer(dict(obs))
                self.assertEqual(len(agent.features(agent.plans())), 14)
            finally:
                env.close()

    def test_common_prefix_and_early_termination(self):
        for name in ['fresh_fit', 'fresh_tune', 'fresh_test']:
            with np.load(HERE / (name + '.npz')) as data:
                n = int(data['n'])
                y, x, a = data['y'], data['x'], data['a']
                self.assertEqual(y.shape, (4,n,6))
                self.assertEqual(x.shape, (4,n,5,14))
                self.assertEqual(a.shape, (4,n,6,LIMIT))
                self.assertTrue(np.isin(a, [-1,0,1,2,5]).all())
                self.assertTrue(np.isin(y, [0,1]).all())
                self.assertFalse(((a[...,1:] >= 0) & (a[...,:-1] < 0)).any())
                for k, t in enumerate(CLOCKS[:-1]):
                    np.testing.assert_array_equal(a[:,:,k,:t], a[:,:,-1,:t])
                    done = x[:,:,k,0] < 0
                    np.testing.assert_array_equal(done, a[:,:,-1,t] < 0)
                    np.testing.assert_array_equal(y[:,:,k][done], y[:,:,-1][done])

    def test_seed_replay_first_and_last(self):
        for j, level in enumerate(LEVELS):
            env = gym.make(level)
            try:
                for name in ['fresh_fit', 'fresh_tune', 'fresh_test']:
                    with np.load(HERE / (name + '.npz')) as data:
                        for i in [0, int(data['n'])-1]:
                            row = record(env, int(data['start']) + j*100000 + i)
                            for key, values in zip('yxa', row):
                                self.assertTrue(np.array_equal(values, data[key][j,i]))
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
