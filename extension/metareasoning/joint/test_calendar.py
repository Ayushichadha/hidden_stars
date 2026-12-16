"""Exhaustive finite examples for the distinction between reading and scheduling."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
import unittest


def value(rows, menu=None):
    """menu=None permits skipping any bit. Otherwise each listed bit is mandatory
    until the policy commits irrevocably to its prediction (possibly for later use).
    Pay one tenth of a reward unit per read.
    """
    @lru_cache(None)
    def solve(indices, t):
        commit = max(sum(rows[i][-1] == bit for i in indices) for bit in (0,1))
        if t == 3:
            return F(commit)
        choices = [F(commit)]
        if menu is None or t not in menu:
            choices.append(solve(indices,t+1))
        if menu is None or t in menu:
            choices.append(sum(solve(tuple(i for i in indices if rows[i][t] == b), t+1)
                               for b in (0,1))-F(len(indices),10))
        return max(choices)
    return solve(tuple(range(len(rows))),0)/len(rows)


def example():
    rows = [(g, a, b, b if g else a) for g,a,b in product(range(2),repeat=3)]
    fixed = {bits: value(rows, tuple(j for j,b in enumerate(bits) if b))
             for bits in product(range(2),repeat=3)}
    return value(rows), fixed


class Calendar(unittest.TestCase):
    def test_nonmonotone(self):
        adaptive, fixed = example()
        self.assertEqual(adaptive, F(4,5))
        self.assertEqual(max(fixed.values()), F(3,4))
        self.assertEqual(fixed[(1,1,1)], F(3,4))
        self.assertLessEqual(max(v for k,v in fixed.items() if sum(k)<3),F(13,20))

    def test_monotone(self):
        for labels in product(range(2),repeat=4):
            rows = [(0,)*(3-j)+(1,)*j+(labels[j],) for j in range(4)]
            fixed = max(value(rows, tuple(j for j,b in enumerate(bits) if b))
                        for bits in product(range(2),repeat=3))
            self.assertEqual(value(rows),fixed)


if __name__ == '__main__':
    print(example())
    unittest.main()
