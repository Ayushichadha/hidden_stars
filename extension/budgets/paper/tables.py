"""Produce the native-unit tables and verify numerical anchors in the paper."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def rows(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))


def write_native():
    source = rows('allocation/tasks.csv')
    body = []
    for r in source:
        values = [r['task'],r['name']] + [f"{float(r[k]):.6f}" for k in
                ('scale','paired_race','independent_race','paired_fixed4')]
        body.append(' & '.join(values)+r'\\')
    (HERE/'native.tex').write_text(r'''\begin{table}[ht]
\caption{Average gains in each task's native units over 48 campaigns per task. The archive scale is the denominator used to compare tasks. A positive Thomson gain indicates a reduction in energy.}
\centering\small
\begin{tabular}{rlrrrr}
\toprule
ID & Objective & Scale & Paired race & Independent race & Paired $4\times8$\\
\midrule
'''+'\n'.join(body)+r'''
\bottomrule
\end{tabular}
\end{table}
''')


def write_example():
    data = json.loads((BASE/'live/sessions/R02.json').read_text())['trials']
    row = rows('live/results.csv')[1]
    assert row['sid']=='R02'
    body = []
    for i,(r,total) in enumerate(zip(data,json.loads(row['test_by_program']),strict=True),1):
        label = r'\texttt{'+r['program']+'}'
        body.append(f"{i} & {label} & {r['gain']:.6f} & {total-float(row['initial']):.6f} & {total:.6f}"+r'\\')
    (HERE/'example.tex').write_text(r'''\begin{table}[ht]
\caption{R02, the first common-case session. The selector retained trial two. The last two columns were unavailable during search.}\label{tab:trial}
\centering\small
\begin{tabular}{rlrrr}
\toprule
Trial & Program & Development gain & Test gain & Final test radius sum\\
\midrule
'''+'\n'.join(body)+r'''
\bottomrule
\end{tabular}
\end{table}
''')


if __name__ == '__main__':
    write_native()
    write_example()
