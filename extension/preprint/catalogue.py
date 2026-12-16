"""Typeset the task census from the project CSVs, with checks on counts."""
from pathlib import Path
import csv


def escape(s):
    return ''.join({'_':r'\_', '&':r'\&', '×':r'$\times$', '±':r'$\pm$', 'σ':r'$\sigma$',
                    '²':r'$^2$', '³':r'$^3$', '≤':r'$\le$', '≥':r'$\ge$',
                    '{':r'\{', '}':r'\}', 'ő':r'\H{o}', '–':'--', '§':r'\S{}',
                    '^':r'\textasciicircum{}', '%':r'\%'}.get(c, c) for c in s.strip())


def make(d):
    a = list(csv.DictReader((d/'catalogue.csv').open()))
    b = list(csv.DictReader((d/'external/arena.csv').open()))
    assert len(a) == 67 and len(b) == 27
    s = [r"""\section{Problem catalogue and evaluation scope}
The identifiers follow \citet{georgiev}. The first two columns of counts give wins by tactic A and tactic B on the 80 held-out starts in the screen. The third gives ties. D denotes direct scoring on restricted constructions, B a sufficient construction for a bound and P a proxy. The final column gives the signed gain of the fitted initial assignment over the development-selected constant in each problem's own units, rounded to four significant figures. It differs from the later comparison against both constants on fresh starts. Problem titles link to the pinned source statements.
\begingroup\small\setlength{\tabcolsep}{4pt}
\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{.43\linewidth}ccrrrr@{}}
\caption{All 67 mathematical screens. No scores are pooled across problems.}\\
\toprule ID&Problem&Type&Goal&A&B&Ties&Gain\\\midrule\endfirsthead
\toprule ID&Problem&Type&Goal&A&B&Ties&Gain\\\midrule\endhead
\bottomrule\endfoot"""]
    for x in a:
        counts = [x[k] for k in ['eval_A_wins','eval_B_wins','eval_ties']]
        assert sum(map(int, counts)) == 80
        v = format(float(x['gain']),'.4g')
        if 'e' in v:
            m, t = v.split('e')
            v = m + r'\!\times\!10^{'+str(int(t))+'}'
        name = r'\href{'+x['source']+'}{'+escape(x['title'])+'}'
        s.append(' & '.join([x['id'], name, x['scope'][0].upper(), x['sense'], *counts, '$'+v+'$'])+r'\\')
    s.append(r"""\end{longtable}\endgroup
\subsection{Constructions, moves and checks}
The definitions below specify the finite instances and the interpretation of each reported score. The archive preserves the full precision of all evaluations and the fitted cutoffs. Each paragraph follows the same order, giving the instance, move budget, verification procedure and restriction.
\begingroup\small""")
    for x in a:
        s.append(r'\Needspace{5\baselineskip}\par\noindent\textbf{'+x['id']+r'. '+escape(x['title'])+r'.}\enspace '+
                 ' '.join(escape(x[k]).rstrip('.')+'.' for k in ['instance','moves','check','caveat'])+r'\par\smallskip')
    s.append(r"""\endgroup
\subsection{Public evaluator coverage}
The table records the local evaluator snapshot of 15 December 2026. A flag indicates that the source listed the task as under review. Counts refer to evaluator invocations with finite returns. They do not measure valid record submissions.
\begingroup\small
\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{.61\linewidth}crr@{}}
\caption{EinsteinArena evaluator checks. Names link to the corresponding task pages.}\\
\toprule ID & Problem & Goal & Runs & Flag\\\midrule\endfirsthead
\toprule ID & Problem & Goal & Runs & Flag\\\midrule\endhead
\bottomrule\endfoot""")
    assert sum(int(x['finite']) for x in b) == 35
    for x in b:
        s.append(' & '.join([x['id'], r'\href{'+x['problem_url']+'}{'+escape(x['title'])+'}',
                            x['scoring'][:3], x['finite'], 'yes' if x['under_review']=='True' else 'no'])+r'\\')
    return '\n'.join(s)+r'\end{longtable}\endgroup'
