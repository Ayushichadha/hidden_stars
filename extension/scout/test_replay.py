"""Run with python -m unittest discover -s extension/scout from the repository root."""
import itertools
import json
import unittest

import numpy as np
import pandas as pd

import replay


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, cls.x, cls.y, cls.valid = replay.read_data()

    def test_complete_archive(self):
        self.assertEqual(self.x.shape, (3686,6,6))
        self.assertEqual(self.valid.sum(),949057)
        self.assertEqual(self.y[:,3].sum(),494654)
        self.assertEqual(self.y.max(axis=1).sum(),495936)
        self.assertTrue((self.y < self.valid[:,None]).all())

    def test_reject_leakage_and_unmatched_clock(self):
        raw = pd.read_csv(replay.BASE)
        matrix = pd.read_csv(replay.OUTCOMES)
        with self.assertRaises(ValueError):
            replay.align(raw,matrix.iloc[1:])
        raw.loc[0,"hard_intervene"] = 1
        with self.assertRaises(ValueError):
            replay.align(raw,matrix)

    def test_crossfit_disjoint_and_embargoed(self):
        counter = np.zeros_like(self.ids)
        for tr,te in replay.partitions(self.ids):
            counter[te] += 1
            self.assertTrue(np.all((self.ids[tr]<self.ids[te].min()-110) |
                                   (self.ids[tr]>self.ids[te].max()+110)))
            self.assertEqual(self.y[tr].sum(axis=0).argmax()+2,5)
        self.assertTrue((counter==1).all())

    def test_stop_never_consumes_future(self):
        class Predict:
            def __init__(self, t, target):
                self.t = t
                self.target = target
            def predict(self, x):
                if self.t > self.target or not np.isfinite(x).all():
                    raise AssertionError("Read post-stop state.")
                return np.full((len(x),5-self.t),int(self.t < self.target))
        for target in range(6):
            x = self.x[:5].copy()
            x[:,target+1:] = np.nan
            models = [Predict(t,target) for t in range(5)]
            for kind in ["score","state","history","trees"]:
                self.assertTrue(np.all(replay.select(x,models,kind)==target))

    def test_marginal_against_brute_force(self):
        y = np.arange(12).reshape(4,3)**2
        a = np.array([0,2,0,1])
        fold = np.array([0,0,0,1])
        brute = np.mean([y[np.arange(4),list(z)+[1]].sum()
                         for z in itertools.permutations(a[:3])])
        self.assertAlmostEqual(replay.marginal_return(y,a,fold),brute)

    def test_score_output_and_decomposition(self):
        report = json.loads((replay.HERE/"summary.json").read_text())
        choices = pd.read_csv(replay.HERE/"choices.csv")
        for policy in ["clock","score","state","history","trees","trigger","oracle"]:
            actions = choices[policy].to_numpy()-2
            self.assertTrue(((actions>=0)&(actions<6)).all())
            net = self.y[np.arange(len(self.ids)),actions]-self.y[:,3]
            saved = report[policy]
            self.assertAlmostEqual(saved["gain_pp"],100*net.sum()/self.valid.sum())
            self.assertAlmostEqual(saved["gain_pp"],saved["shuffled_gain_pp"]+
                                   saved["matched_assignment_pp"])
            self.assertEqual(net.sum(),saved["gross_correct"]-saved["gross_lost"])
            self.assertEqual(net.sum(),sum(saved["net_tokens_by_id110"]))


if __name__ == "__main__":
    unittest.main()
