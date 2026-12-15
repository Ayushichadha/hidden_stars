"""Run Q16 v1 from this directory. All clock indices in code are k-2."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


class Paths:
    def __init__(self, raw):
        self.ids = raw[:, 0]
        self.c = raw[:, 1:15:2]
        self.age = raw[:, 2:15:2]
        self.b = raw[:, 15::2]
        assert np.all(np.diff(self.c) <= 0) and np.all(np.diff(self.b) <= 0)
        self.y = ((self.c[:, 1:] == 0) | (self.b[:, ::-1] == 0)).astype(int)
        self.i = np.arange(len(raw))

    def features(self, j):
        return np.column_stack((self.c[:, 0], self.age[:, 0], self.c[:, j+1],
                                self.age[:, j+1], self.c[:, j]-self.c[:, j+1]))

    def value(self, k):
        return self.y[self.i, k]

    def reactive(self, c, d):
        stop = (self.c[:, 1:] >= c) | (self.age[:, 1:] >= d)
        stop[:, -1] = True
        return stop.argmax(1)


def backward(dev, target, mode):
    actions = [np.full(len(p.i), 5) for p in (dev, target)]
    for s, j in enumerate(range(4, -1, -1)):
        rows = dev.i[(dev.i//2400 == s) & (dev.c[:, j+1] > 0)]
        gain = dev.y[:, j] - dev.value(actions[0])
        if mode == 'local':
            gain = (dev.b[:, 0] == 0).astype(int) - (dev.c[:, j+2] == 0)
        if mode != 'time':
            model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=50,
                                        random_state=102+j)
            model.fit(dev.features(j)[rows], gain[rows])
        for p, a in zip((dev, target), actions):
            pred = gain[rows].mean() if mode == 'time' else model.predict(p.features(j))
            a[(pred > 0) & (p.c[:, j+1] > 0)] = j
    return actions[1]


def stats(y, base):
    d = y-base
    counts = np.bincount(d+1, minlength=3)
    sim = np.random.default_rng(178).multinomial(len(d), counts/len(d), 10000)
    return dict(solves=int(y.sum()), rate=y.mean(), gain=d.mean(),
                rescues=int(counts[2]), losses=int(counts[0]),
                ci=np.quantile((sim[:, 2]-sim[:, 0])/len(d), [.025, .975]).tolist())


def main():
    subprocess.run(['sha256sum', '-c', 'design.sha256'], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = tmp+'/worker'
        subprocess.run(['g++', '-std=c++17', '-O3', 'worker.cpp', '-o', exe], check=True)

        def generate(start, n):
            raw = subprocess.check_output([exe, str(start), str(n), '0'])
            return np.loadtxt(raw.splitlines(), delimiter=',', dtype=int)

        dev = Paths(generate(10000, 12000))
        tune = Paths(generate(30000, 4000))
        clock = int(tune.y.sum(0).argmax())
        grid = [(c, d) for c in [1, 2, 3, 4, 5, 99] for d in [0, 3, 6, 9, 12, 18, 24, 36, 99]]
        rule = max(grid, key=lambda r: tune.value(tune.reactive(*r)).sum())
        test = Paths(generate(100000, 20000))
        raw = generate(500000, 100)
    result = dict(clock=clock+2, rule=rule, tuning=tune.y.mean(0).tolist())
    choices = {mode: backward(dev, test, mode) for mode in ('endpoint', 'local', 'time')}
    choices['reactive'] = test.reactive(*rule)
    base = test.value(clock)
    for j in range(6):
        result[str(j+2)] = stats(test.value(j), base)
    for name, k in choices.items():
        result[name] = stats(test.value(k), base)
        result[name]['planned_counts'] = np.bincount(k, minlength=6).tolist()
    for name in ['reactive', 'time', 'local']:
        result['endpoint_vs_'+name] = stats(test.value(choices['endpoint']), test.value(choices[name]))
    result['oracle'] = stats(test.y.max(1), base)
    np.savetxt('heldout.csv', np.column_stack([test.ids, test.y]+[k+2 for k in choices.values()]),
               fmt='%d', delimiter=',', header='id,y2,y3,y4,y5,y6,y7,'+','.join(choices), comments='')
    raw = raw[raw[:, 3] > 0][:64]
    cards = np.loadtxt('cards.txt', dtype=int)
    assert np.array_equal(raw[:, 1:5], cards[:, 1:])
    pilot = Paths(raw)
    restart = np.loadtxt('restart.txt', delimiter=',', dtype=int)
    assert len(set(restart)) == 30 and 1 <= restart.min() <= restart.max() <= 64
    act = np.where(np.isin(cards[:, 0], restart), 0, 5)
    value = pilot.value(act)
    result['pilot'] = {str(k+2): stats(value, pilot.value(k)) for k in (0, 5)}
    result['pilot']['oracle'] = int(pilot.y[:, [0, 5]].max(1).sum())
    np.savetxt('pilot.csv', np.column_stack((cards[:, 0], pilot.ids, act+2, pilot.y[:, [0, 5]])),
               fmt='%d', delimiter=',', header='card,id,choice,y2,y7', comments='')
    Path('results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
