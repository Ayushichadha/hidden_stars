"""Check selected printed tables against raw or summary data, without rewriting any file.

Usage: python check.py /path/to/hidden_stars/extension
The paper directory can be overridden by --paper to check an extracted source bundle.
"""
from pathlib import Path
import argparse
import csv
import json
import re
import numpy as np

args = argparse.ArgumentParser(description=__doc__)
args.add_argument('root', type=Path)
args.add_argument('--paper', type=Path)
args = args.parse_args()
ext = args.root
study = ext / 'metareasoning'
paper = args.paper or study / 'paper'
bench = ext / 'benchmarks'
cost = ext / 'costs'
main = 'main' if (paper / 'main.tex').is_file() else 'preprint'
app = 'appendix' if main == 'main' else 'public_appendix'
checked = 0


def load(path):
    return json.loads(path.read_text())


def csvrows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def tab(file, label):
    s = (paper / (file+'.tex')).read_text().split(label, 1)[1]
    block = s.split(r'\midrule', 1)[1].split(r'\bottomrule', 1)[0]
    return [line.strip().split('&') for line in block.splitlines() if '&' in line]


def check(printed, expected):
    global checked
    tokens = re.findall(r'[+-]?(?:\d*\.\d+|\d+)', ''.join(' '+cell for cell in printed).replace(',', ' ').replace(r'\,', ' '))
    # Replace thousands separators in cells only if the comma is outside an interval.
    if len(tokens) != len(expected):
        tokens = []
        for cell in printed:
            source = cell if '[' in cell else cell.replace(',', '')
            tokens += re.findall(r'[+-]?(?:\d*\.\d+|\d+)', source)
    assert len(tokens) == len(expected), (tokens, expected)
    for t, v in zip(tokens, expected):
        digits = len(t.partition('.')[2])
        tolerance = 0.5*10**(-digits) if digits else 0.
        assert abs(float(t)-v) <= tolerance+1e-11, (printed, t, v)
        checked += 1


def optimal(x, y):
    # Fold the tree bottom-up by aggregating all rows with a common history.
    v = y[:, -1].astype(float)
    for t in reversed(range(5)):
        _, group = np.unique(x[:, :t+1].reshape(len(y), -1), axis=0, return_inverse=True)
        switch = np.bincount(group, weights=y[:, t]) > np.bincount(group, weights=v)
        v = np.where(switch[group], y[:, t], v)
    return v.sum()


def nav(path):
    data = np.load(path)
    result = []
    for x, y in zip(data['x'], data['y']):
        z = np.where(x[:, :, 0]<0, -1, 2*(x[:, :, 10]>=0)+(x[:, :, 6]>=2))
        init = sum(y[z[:,0]==b].sum(axis=0).max() for b in np.unique(z[:,0]))
        result.append([max(y.sum(0)), init, optimal(z, y), optimal(x, y), y.max(1).sum()])
    return np.array(result)


navrows = nav(bench/'babyai/fresh_test.npz')
printed = tab(main, 'tab:nav')
for r, v in zip(printed[:-1], navrows, strict=True):
    check(r[1:], v)
check(printed[-1][1:], navrows.sum(0)/80)
assert np.all(navrows.sum(0) == [5243, 5251, 5266, 5923, 6198])
heldout = nav(study/'baby/heldout.npz').sum(0)
assert list(heldout[[0,1,2,4]]) == [2121, 2122, 2134, 2510]
sets = tab(main, 'tab:sets')
online = tab(main, 'tab:online')
feedback = load(bench/'feedback_math/summary.json')
for j, name in enumerate(['cap5', 'cycle7']):
    q = load(bench / 'math' / (name+'_new.json'))['test']
    for k, method in enumerate(['reactive', 'learned']):
        check(sets[2*j+k][2:], [q[method]['gain'], *q[method]['bonferroni']])
    d = feedback['tasks'][name]
    check(online[j][1:], [d['mean'], d['best_mean'], d['min_gain'], d['min_gain']-feedback['width']])

paid = tab('primary', 'tab:paid')
data = np.load(study/'confirmation/paths.npz')
y = data['terminal']
z = data['initial_score']
n = len(y)
base = sum(y[z==s].sum(0).max() for s in np.unique(z))/n
threshold = data['threshold']
for row, label in zip(paid, ['0.01', '0.03'], strict=True):
    t = data['t'+label]
    q = data['q'+label]
    c = float(label)
    net = (y[np.arange(n),t]-q*c).mean()
    repeated = (y[np.arange(n),threshold]-np.minimum(threshold,4)*c).mean()
    low = load(study/'confirmation/results.json')[label]['lower']
    check(row, [c, q.mean(), net-base, low[0], net-repeated, low[1]])

p = load(study/'control/replication.json')
for r, k in zip(tab('paid_appendix', 'Comparator for paid'), ['vs_initial','vs_permuted','vs_real'], strict=True):
    check(r[1:], [p['mean'][k], *p['limits'][k]])
records = csvrows(study/'agents/results.csv')
controls = ['fixed','initial','threshold','dp']
for i,r in enumerate(tab('agent_appendix', 'tab:livecards')):
    sid = r[0].strip() if i < 12 else controls[i-12]
    check(r[2:], [float(a[k]) for a in records if a['session']==sid for k in ['gross','reads','net']])
for r in tab('agent_appendix', 'tab:liveplans'):
    a = next(a for a in csvrows(study/'spencer/results.csv') if a['plan'] in r[1])
    vals = ['mean','four_or_more'] + (['vs_W','lo','hi'] if float(a['vs_W']) else [])
    check(r[2:], [float(a[k]) for k in vals])
archive = load(ext/'scout/summary.json')
for r,k in zip(tab(app, 'Archived exact-budget replay'), ['clock','trigger','score','state','history','trees','oracle'], strict=True):
    d = archive[k]
    check(r[1:], [d['micro_pct'],d['macro_pct']] + ([] if k=='oracle' else [d['changed']]) +
          ([] if k=='clock' else d['by_width_95pp']['110']))
geo = load(bench/'geometry/fresh_results.json')
for i,r in enumerate(tab(app,'tab:geo')):
    d = geo[str(i)]
    check(r[1:], [d['means'][d['clock']], d['trees']['gain']*1e6, *np.multiply(d['trees']['ci'],1e6)])
timing = load(bench/'timing.json')
for r,k in zip(tab(app, 'tab:timing'), ['navigation', 'cap5', 'cycle7'], strict=True):
    check(r[2:], np.diff(timing[k]))
m = load(cost/'worker/summary.json')['modes']
for r, k in zip(tab('costs', 'Later reads'), ['initial','threshold','0.01','0.03'], strict=True):
    d=m['direct'][k]
    check(r[1:], [d['mean']['size'], d['mean']['reads'], d['mean_ms']['cpu'], m['checked'][k]['mean_ms']['cpu']])
rows = csvrows(cost/'matrix/cpu_envelope.csv')
for i,r in enumerate(tab('costs','Best own tactic')):
    a, b = rows[2*i:2*i+2]
    check(r[1:], [float(a[k]) for k in ['budget_us','stop_score','best_score']] + [float(b['best_score'])])
live = load(cost/'live/summary.json')
for i,r in enumerate(tab('costs', 'Tried pure W')):
    d = live[['disclosed','opaque'][i//2]][['visible','masked'][i%2]]
    check(r[2:],[d['score'], d['tested_W']*10, 10, round(d['cpu_ms']), d['seconds']])
alf = load(bench/'alf/results.json')
for r,k in zip(tab(app,'tab:alf'),['never','at2','trees','agent','repeat','oracle'],strict=True):
    check(r[1:], [alf[h][k] if k=='oracle' else alf[h][k]['solves'] for h in ['12','20','50']])
queens = load(ext/'queens/replication.json')['16']
for r,k in zip(tab(app,'Changing the default on'),['late','never'],strict=True):
    v = queens[k]
    check(r[1:], [v[metric] for metric in ['baseline','policy','rescues','losses']] + [v['rescues']-v['losses']])
initial=load(bench/'babyai/results.json')['rates']
fresh=load(bench/'confirmation.json')
for j,r in enumerate(tab(app,'Success by level in percent')):
    if j<4:
        check(r[2:], [100 * initial[k][j] for k in ['frontier','door','clock','reactive','learned']])
    else:
        check(r[2:], [100 * fresh[k]['levels'][j-4] for k in ['frontier','door','clock','reactive','trees','fitclock','prefix']])
bounds = load(bench/'search_bounds.json')
initial=load(bench/'geometry/results.json')
for j,r in enumerate(tab(app,'Geometry means with')):
    id = str(j%3)
    d = (initial if j<3 else geo)[id]
    check(r[1:], [500 if j<3 else 1000,d['means'][d['clock']], d['trees']['mean'],d['reactive']['mean']]+
          ([] if j<3 else [bounds[id]['prefix']])+[d['oracle']['mean']])
for j,r in enumerate(tab(app,'Discrete search in native')):
    name = ['cap5','cycle7'][j%2]
    if j<4:
        d = load(bench/'math/summary.json')[name] if j<2 else load(bench/'math'/(name+'_new.json'))
        test = d['test']
        check(r[2:], [test['fixed']['mean'],max(d['clocks']),test['reactive']['mean'],test['learned']['mean']] +
              ([] if j<2 else [bounds[name]['initial']]) + [test['oracle']['mean']])
    else:
        d=feedback['tasks'][name]
        check(r[2:], [d['clocks'][2+j%2],max(d['clocks']),d['mean'],d['best_mean']])
print('Checked', checked, 'printed numbers including nominal and adjusted endpoints.')
print('BabyAI totals (clock, initial, history, all features, hindsight)', navrows.sum(0), heldout)
print('Best exact-size cap assignment', base)

deadline = csvrows(cost/'matrix/summary.csv')
for r, (key, us) in zip(tab('costs', 'Timely moves'), [('W','0'), ('T','0'), ('W','400'), ('T','400')], strict=True):
    d = next(t for t in deadline if t['plan']==key*8 and t['deadline_us']==us)
    check(r[2:], [float(d['score']), float(d['timely_moves']), float(d['cpu_us'])/1000, float(d['wall_us'])/1000])
print('Verified',checked,'numbers in total, including the deadline study.')
