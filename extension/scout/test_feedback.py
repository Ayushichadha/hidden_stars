import json
import unittest
import numpy as np
import pandas as pd
import replay


class FeedbackTests(unittest.TestCase):
    def test_paired_gain(self):
        ids, x, y, v = replay.read_data()
        results = json.loads((replay.HERE/'feedback.json').read_text())
        rows = pd.read_csv(replay.HERE/'feedback.csv')
        for name, summary in results.items():
            online = rows[name].values-2
            initial = rows[name+'_initial'].values-2
            self.assertTrue(((initial>=0)&(initial<=5)).all())
            gain = (y[np.arange(len(ids)),online]-y[np.arange(len(ids)),initial]).sum()
            self.assertAlmostEqual(gain*100/v.sum(),summary['feedback_pp'])
            self.assertEqual(int((online!=initial).sum()),summary['changes'])

    def test_no_future_information(self):
        _, x, y, _ = replay.read_data()
        z = np.repeat(x[:, :1],6,axis=1)
        for j in range(5):
            self.assertTrue(np.array_equal(replay.features(z,j,'state'),x[:,0,:5]))
            self.assertTrue(np.array_equal(replay.features(z,j,'score'),x[:,0,5:]))
