"""Render the allocation summary as a 6.6-inch vector figure."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

INK = '#123349'
TEAL = '#006D66'
RUST = '#A3421C'
GREY = '#C5D1D5'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
                     'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.edgecolor': GREY, 'axes.linewidth': .7,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'pdf.fonttype': 42,
                     'xtick.major.size': 3, 'ytick.major.size': 0})
POLICIES = ('race', 'fixed8', 'sweep', 'fixed4', 'greedy', 'ucb')
LABELS = ('Halving', '8 × 4', '16 × 2', '4 × 8', 'Greedy', 'UCB')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(root):
    scores = {r['policy']: r for r in read(root/'summary.csv')}
    rows = [r for r in read(root/'variance.csv') if r['age'] == 'all']
    fig = plt.figure(figsize=(6.6, 4.7))
    a = fig.add_axes([.115, .565, .38, .30])
    b = fig.add_axes([.595, .565, .38, .30])
    c = fig.add_axes([.115, .18, .86, .225])
    for j, (ax, metric, title) in enumerate([(a, 'test', 'A   Held-out gain'),
                                            (b, 'optimism', 'B   Development minus test')]):
        ax.set_title(title, fontsize=10, weight='bold', loc='left', pad=7)
        x = np.array([[float(scores[arm+'_'+p][metric]) for p in POLICIES]
                      for arm in ('paired', 'independent')])
        y = np.arange(len(POLICIES))[::-1]
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#DFE6E8', lw=.6)
        for k in range(len(y)):
            ax.plot(x[:, k], [y[k]+.095, y[k]-.095], color=GREY, lw=1.25, zorder=1)
        ax.scatter(x[0], y+.095, color=TEAL, marker='o', s=28, label='Paired starts', zorder=2)
        ax.scatter(x[1], y-.095, color=RUST, marker='s', s=22, label='Independent starts', zorder=2)
        ax.set_yticks(y, LABELS if j == 0 else ['']*len(y))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=.115, y=.13)
    fig.legend(*a.get_legend_handles_labels(), loc='upper center', frameon=False, ncol=2,
               bbox_to_anchor=(.55, 1.012), handlelength=.9, columnspacing=2)
    fig.text(.545, .471, 'Mean gain in task-specific reference units', ha='center')
    c.set_title('C   Variance of paired differences relative to independent starts',
                fontsize=10, weight='bold', loc='left', pad=7)
    x = np.arange(len(rows))
    heights = [float(r['ratio']) for r in rows]
    c.spines['left'].set_visible(True)
    c.set_ylabel('Variance ratio')
    c.set_ylim(0, max(1.05, max(heights)+.045))
    c.set_yticks([0, .5, 1])
    c.set_xticks(x, [r['task'].capitalize() for r in rows])
    c.set_axisbelow(True)
    c.grid(axis='y', color='#DFE6E8', lw=.6)
    c.axhline(1, ls='--', color=RUST, lw=1)
    bars = c.bar(x, heights, width=.68, color=[INK]+[TEAL]*(len(rows)-1))
    c.bar_label(bars, fmt='%.2f', label_type='edge', padding=3, color=INK, fontsize=9)
    c.set_xlabel('AlphaEvolve problem ID')
    fig.savefig(root/'allocation.pdf', metadata={'CreationDate': None})


if __name__ == '__main__':
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
