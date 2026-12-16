"""Create a standalone LaTeX tree from the checked study sources and data."""
from pathlib import Path
import csv
import catalogue
import json
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parent
M = E/'metareasoning/paper'
B = E/'budgets/paper'
H = E/'paper'
J = M.parent/'joint'
OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True, parents=True)
if any(OUT.iterdir()):
    raise ValueError('Choose an empty directory for the standalone source tree.')


def section(path, start=1, end=None):
    return '\n'.join(path.read_text().splitlines()[start-1:end])+'\n'


def emit(file, content):
    content = content.replace(r'\newpage', '').replace('Appendix~', 'Section~')
    content = content.replace(r'\begin{figure*}', r'\begin{figure}').replace(r'\end{figure*}', r'\end{figure}')
    content = content.replace(r'\begin{table*}', r'\begin{table}').replace(r'\end{table*}', r'\end{table}')
    content = content.replace('[t]\n', '[htbp]\n').replace('[ht]\n', '[htbp]\n')
    content = content.replace(r'\cite{', r'\citep{')
    content = content.replace(r'\ref{eq:mix}', r'\ref{eq:shuffle}').replace('in Table 1', r'in Table~\ref{tab:scout}')
    content = content.replace('Xu et al.\\ '+r'\citep{xu}', r'\citet{xu}')
    content = content.replace('the authors\' responsibility', "the author's responsibility")
    content = content.replace(r'\section{Scout: a frozen intervention inside a reasoner}', r'\section{A frozen intervention inside Scout}\label{scout}')
    content = content.replace(r'\section{A fresh test with verifiable solutions}', r'\section{How the default affects the value of a restart}')
    content = content.replace('the earlier study', 'the original study')
    content = content.replace(r'Appendices B.8', r'Appendices B.8')
    content = content.replace('Section~\\ref{app:other} covers additional geometric, household and recurrent-worker controls.', '')
    content = content.replace('Section~\\ref{app:other}). A manager', 'Section~\\ref{scout}). A manager')
    content = content.replace('New test cases per block','New test cases/block').replace('Evaluations per search','Evaluations/search').replace('Searches per block','Searches/block')
    content = content.replace(r'\subsection{Where reading adds little}',r'\section{Where reading adds little}')
    content = content.replace(r'\section{Additional comparisons}',r'\section{Geometric search and the timing of information}')
    content = content.replace('What the comparison measures','A household worker under a deadline')
    content = content.replace('A household decision with a language agent','A decision after two commands')
    if file == 'scout':
        content = content.replace('0.1593]', '0.1592]')
    content = content.replace(r'\begin{center}',r'\begin{center}\begin{minipage}{\linewidth}\centering')
    content = content.replace(r'\end{center}',r'\end{minipage}\end{center}')
    content = content.replace(r'../allocation/allocation.pdf', 'allocation.pdf')
    content = re.sub(r'\\includegraphics\[width=[^]]+\]{(fits.png|costs.png|architecture.pdf|replication.pdf|contrast.pdf|scout.pdf)}',
                     lambda m: r'\includegraphics[width=.76\linewidth]{'+m[1]+'}', content)
    content = re.sub(r'(\\captionof{table}{Original frozen [^\n]+)', r'\1\\label{tab:scout}', content)
    content = re.sub(r'\n{3,}', '\n\n', content)
    (OUT/(file+'.tex')).write_text(content.strip()+'\n')


for name in ('policy.tex','opening.tex','audit.tex','joint.tex'):
    shutil.copy(HERE/name, OUT)
for directory, names in [(M,'architecture.pdf observable.png fits.png price.png decisions.pdf costs.png'),
                         (B,'loop.pdf example.pdf outcomes.pdf'), (B.parent/'allocation','allocation.pdf'),
                         (H,'timing.pdf scout.pdf contrast.pdf replication.pdf'), (J,'joint.pdf'), (M.parent/'inspection','inspection.pdf'), (B.parent/'reuse','reuse.pdf')]:
    for f in names.split():
        shutil.copy(directory/f, OUT)
pre, old, app, camp = M/'preprint.tex', H/'score.tex', M/'public_appendix.tex', B/'budgets.tex'
assert section(pre, 65, 65).startswith(r'\section{What a supervisor')
assert section(old, 109, 109).startswith(r'\section{Scout')
assert section(app, 206, 206).startswith(r'\section{Additional')
assert section(camp, 46, 46).startswith(r'\section{Introduction}')
emit('framework', section(pre,46,61)+section(HERE/'contributions.tex')+section(pre,244,253)
     +section(HERE/'context.tex')+section(pre,65,145).replace(r'\input{method}', section(M/'method.tex')))
emit('scout', section(old,109,257)+r'\subsection{What does waiting buy?}'+'\n'+section(old,379,395))
emit('navigation',section(pre,146,241)+section(M/'primary.tex',1,24))
emit('inspection',section(HERE/'inspection.tex').replace('%INSPECTION_ROWS',section(M.parent/'inspection/values.tex').strip()))
emit('controls',section(M/'primary.tex',25,35)+section(app,206,250))
emit('restarts',r'\section{A choice among search operators}'+'\n'+section(old,258,361))
rep = section(E/'autoresearch/report.tex',43).split(r'\boxtext{\textbf{Implication')[0]
rep = re.sub(r'\\topic{[^}]+}', r'\\section',rep).replace(r'\sub{',r'\subsection{')
for caption in ['Fresh comparisons of eleven initial assignments, with 512 starts per problem.',
                'Packing with and without advance preparation.',
                'Test means relative to the validation-selected schedule in 16 conditions.']:
    rep = rep.replace(r'\begin{center}\small', r'\begin{center}\captionof{table}{'+caption+r'}\small', 1)
emit('screen',section(HERE/'coverage.tex')+rep)
emit('household',section(old,362,376)+section(app,251,279)+section(M/'primary.tex',36))
emit('agents',section(M/'agent_appendix.tex'))
emit('costs',section(M/'costs.tex'))
emit('campaigns',section(camp,46,281).replace(r'\input{reuse}',section(B/'reuse.tex').replace('../reuse/reuse.pdf','reuse.pdf')).replace(r'\section{Introduction}',r'\section{Choosing experiments for a future recommendation}')
     .replace(r'\section{Discussion}',r'\section{Limits of paired experimentation}')
     .replace(r'\input{related}',section(B/'related.tex').replace(r'\section{Related work}',r'\section{Connections to algorithm configuration}')))
emit('discussion',section(HERE/'synthesis.tex')+section(pre,259,261)+section(HERE/'conclusion.tex'))
emit('paid',section(M/'paid_appendix.tex'))
emit('protocols',section(app,1,145).replace('New starts at two prices\\\\',
      'New starts at two prices\\\\\n'+r'& Joint test &\multicolumn{2}{c}{Reuse .01 fit}&65,536& New starts at .025\\'))
emit('archival',section(old,447).split(r'\end{document}')[0])
bud = section(camp,290).split(r'\end{document}')[0]
for n in ('native','example','supplement'):
    bud = bud.replace(r'\input{'+n+'}',section(B/(n+'.tex')))
emit('budgets',bud)
bib = section(M/'references.bib') + section(HERE/'extra.bib')
for entry in section(B/'budgetrefs.bib').split('@')[1:]:
    if entry.split('{')[1].split(',')[0] not in ('baby','hay','alpha','funsearch'):
        bib += '@'+entry
(OUT/'references.bib').write_text(bib)



emit("catalogue", catalogue.make(E/"autoresearch"))

results = json.loads((J/'data/results.json').read_text())
tab, clocks = [], []
for key, label in [('frozen','Frozen policy'), ('initial','Initial size'), ('repeated','Repeated threshold'),
                   ('one_size','One read, exact size'), ('one_bit','One read, initial bit')]:
    row = results['policies'][key]
    gain = f"{row['gain']:.6f}" if key!='frozen' else '--'
    lower = f"{row['lower']:.6f}" if 'lower' in row else '--'
    tab.append(' & '.join([label, f"{row['gross']:.6f}", f"{row['reads']:,}", f"{row['net']:.6f}", gain, lower])+r'\\')
    clocks.append(' & '.join([label, *[f'{x:,}' for x in row['switches']]])+r'\\')
emit('jointvalues','\n'.join(tab))
emit('jointclocks','\n'.join(clocks))
emit('strata','\n'.join(' & '.join(row[:10])+r'\\' for row in list(csv.reader((J/'data/strata.csv').open()))[1:]))
for source, names in [('joint',['jointvalues','jointclocks']), ('audit',['strata'])]:
    path = OUT/(source+'.tex')
    text = path.read_text()
    for name in names:
        sub = OUT/(name+'.tex')
        text = text.replace(r'\input{'+name+'}', sub.read_text().strip())
        sub.unlink()
    path.write_text(text)
