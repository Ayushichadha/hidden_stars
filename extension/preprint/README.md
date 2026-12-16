# A Score Is Not a Policy

[Extended manuscript](score-policy.pdf) · [Research priorities](../NEXT.md) · [Fresh paired evaluation](../metareasoning/joint/) · [Study index](../README.md)

The December 2026 edition brings the studies together in a single signed technical report. The research on choosing experiments has its own estimand and [standalone manuscript](../budgets/paper/budgets.pdf). The extended report is intended for preprint review. It is not a submission or an arXiv upload.

| If you want to inspect | Start with |
|---|---|
| The decision model and proofs | Part I and Appendix A |
| The original recurrent architecture, credit assignment and failure analysis | Part II and Appendices G–J |
| The 65,536-start joint test and the limits of adaptive inspection | Section 14, Table 10 and Appendix M |
| The three neural decoders, finite-sample test, optical digits and actual CPU | Section 15 and [records](../metareasoning/inspection/) |
| The eleven matched research designs and live replication planning | Section 38 and [records](../budgets/reuse/) |
| The independent restart replication and mathematical search screen | Part IV and Appendix L |
| Household decisions, live sessions and cost measurements | Part V |
| The second study on autonomous research | Part VI and Appendix K |
| Scope and interpretation | Part VII |

## Build

Use Python 3.12, TeX Live with latexmk, pdflatex, BibTeX, recommended and extra LaTeX packages, and recommended fonts. The build uses the Python standard library and the checked-in plots. From the repository root run

~~~sh
bash extension/preprint/build.sh
~~~

The output in extension/preprint/build includes the PDF and a self-contained LaTeX archive. Pass an absolute directory to build.sh to change the destination. For editing the extracted document, run `latexmk -pdf -halt-on-error policy.tex` in the extracted directory. To inspect the source before compilation, run `python extension/preprint/assemble.py /tmp/score-source` with an empty destination.

The build reuses the signed study text under paper, metareasoning/paper, budgets/paper and autoresearch. The assembler selects sections by line range from those source files. Keep those versions pinned or review the boundaries when changing them. New sections, framing and technical results are under preprint. The joint tables use data/results.json and data/strata.csv. The neural decoder table comes from metareasoning/inspection/figure.py. The problem catalogue reads the two study CSVs. Other tables are authored LaTeX with separate numerical checks.

## Audit the evidence

~~~sh
python extension/metareasoning/joint/check.py
python extension/metareasoning/paper/check_tables.py extension
bash extension/verify.sh
bash extension/costs/verify.sh
bash extension/budgets/verify.sh
~~~

The first command reconstructs the two new point estimates from printed totals. The remaining commands require the study environment in [the index](../README.md). Checks on the shorter manuscripts cover selected shared entries. They do not verify every sentence in the extended paper. See [earlier replication requirements](../HISTORY.md) for original inputs, the external Astrax archive and the C++ restart worker. Original neural checkpoints and some source lineage are missing. Model inference billing was unavailable.
