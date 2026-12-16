# A Score Is Not a Policy

[Extended PDF](preprint/score-policy.pdf) · [Build and audit](preprint/) · [Next studies](NEXT.md) · [Shorter draft](metareasoning/paper/preprint.pdf) · [LaTeX source](metareasoning/paper/preprint.tex) · [Interactive notebook](metareasoning/explore.html) · [Methods audit](metareasoning/review/audit.md)

When does a progress score justify changing a strategy? We run the same worker from the same starting state under every permitted switch time. This lets us compare a plan chosen at the start with a supervisor that can request more information as the search runs. An additional reading has a hypothetical price in units of the task reward.

## Neural inspection and experimental allocation

[Neural confidence and inspection timing](metareasoning/inspection/) tests every fixed calendar, including early commitment. The study reports original, higher-noise and recalibrated evaluations, a known-channel control, noisy optical digits and CPU measurements. [Adaptive case reuse](budgets/reuse/) compares eleven designs on the same eight-candidate menu.

## Companion study on autonomous research

[Autonomous Research Under Computational Budgets](budgets/paper/budgets.pdf) studies which experiments to run across programs. Its [study guide](budgets/) links the new evidence, the [live session viewer](budgets/live/explore.html), and complete replay commands. The 48 live contexts in that study are separate from the 40 feedback sessions below.

## Follow-up on real costs and feedback

The [cost study](costs/) times cap-set controllers, compares stopping rules at matched CPU budgets and tests explicit feedback in 40 fresh Codex sessions. See the [stopping certificate](costs/proof/), [individual sessions](costs/live/results.csv) and [replay commands](costs/verify.sh).

## Check the single-price follow-up

[65,536 additional starts](metareasoning/joint/) test one frozen rule against both alternatives. At 0.025 vertex per reading the gains are +0.017389 and +0.005352. One later inspection explains almost all the gain over initial commitment. Run `python extension/metareasoning/joint/check.py` from the repository root for the point estimates.

## Check the earlier two-price result

From the repository root, run this command with Python 3.12. The standard library is sufficient.

~~~sh
python3 extension/check_result.py
~~~

It reads the [frozen policies](metareasoning/cap/policies.json) and [32,768 sets of matched outcomes](metareasoning/confirmation/), replays only the purchased readings, and checks the following point estimates. No training, API key, GPU or download is required.

| Price per later reading | Mean reads | Net vertices | Gain over exact initial size | Gain over repeated checking |
|---:|---:|---:|---:|---:|
| 0.01 | 1.0497 | 37.340272 | +0.030915 | −0.003668 |
| 0.03 | 0.8385 | 37.319602 | +0.010245 | +0.007142 |

The first comparator can choose any of six switch times independently for each of eight observed starting sizes. The second checks the threshold at every boundary until switching. All policies use the same 20 candidate proposals. At 0.01 the adjusted lower limit is positive against the first comparator. At 0.03 it is positive against the second. Read the [follow-up design](metareasoning/confirmation/design.md), [results and limits](metareasoning/confirmation/report.md) and [paired bootstrap implementation](metareasoning/confirmation/confirm.py).

## Find an experiment

| Question | Report or evidence | Code |
|---|---|---|
| How does the best policy change with observation price? | [Derivation and population bound](metareasoning/theory/theory.md) · [Related work](metareasoning/theory/literature.md) | [Exact price curve](metareasoning/theory/frontier.py) |
| When does a cap-set search need another reading? | [8,192-start study](metareasoning/cap/report.md) · [32,768-start confirmation](metareasoning/confirmation/report.md) | [Fit and deploy](metareasoning/cap/policy.py) |
| Does the timing rule transfer to another problem? | [7-cycle product](metareasoning/transfer/report.md) | [Transfer evaluation](metareasoning/transfer/analyze.py) |
| Does navigation benefit from two extra bits? | [3,200 fresh BabyAI missions](metareasoning/baby/report.md) · [Earlier 8,000](benchmarks/confirmation.md) | [Controller](metareasoning/baby/sensing.py) |
| How much can a household agent gain? | [ALFWorld replay](metareasoning/household/report.md) | [Replay](metareasoning/household/replay.py) |
| Can a better starting score replace a later observation? | [Circle packing and Crouzeix](metareasoning/control/report.md) | [32 replications](metareasoning/control/replicate.py) |
| Do live agents use the observations they request? | [ASTRA decisions](metareasoning/agents/README.md) · [12 sessions](metareasoning/agents/results.csv) | [Interaction](metareasoning/agents/session.py) · [Replay](metareasoning/agents/evaluate.py) |
| Does seeing one experiment help choose the next? | [Spencer discrepancy pilot](metareasoning/spencer/protocol.md) · [Four sessions](metareasoning/spencer/results.csv) | [Schedule evaluator](metareasoning/spencer/trial.py) |
| Where else can we test these policies? | [67-problem AlphaEvolve screen](autoresearch/report.pdf) · [All rows](autoresearch/catalogue.csv) · [Tao and EinsteinArena](autoresearch/external/report.md) | [Study guide](autoresearch/README.md) · [Rule search](autoresearch/research_loop.py) |

**Interactive results.** Download the [price and agent notebook](metareasoning/explore.html) or the [mathematical search explorer](autoresearch/explorer.html) using GitHub’s **Download raw file** button. Open the saved HTML locally. Both contain their data. The ASTRA label refers to the Codex experimenter sessions. The [earlier Astrax analysis](astra/report.md) replays an independent archive.

## Run the checks

Use Linux, Bash, GNU coreutils and Python 3.12. Run from the repository root.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r extension/requirements.txt
bash extension/verify.sh
~~~

This runs the quick check, 41 checks for selective observation and 48 for mathematical search. The tests use stored data and run offline after installation. Experiment directories include their own protocols, random seeds, regeneration scripts and limitations. Keep the recorded data unchanged for verification. Use a separate working copy for regeneration because some scripts rewrite outputs or require empty output paths.

| To reproduce more | Start here |
|---|---|
| Selective observation and live agent replays | [Detailed instructions](metareasoning/README.md) |
| Navigation simulator and earlier intervention studies | [Benchmark environments](benchmarks/README.md) |
| Mathematical screen, 2,560 rule edits and external pilots | [Source revisions and commands](autoresearch/README.md) |
| Original archived reasoner, Astrax and queens controls | [Earlier study](HISTORY.md) |

To rebuild the shorter working paper with TeX Live, Palatino, natbib and latexmk, run the following from the repository root. The figures are included.

~~~sh
cd extension/metareasoning/paper
latexmk -pdf -halt-on-error preprint.tex
~~~

## Interpret the evidence

The 67-problem screen uses restricted workers, including five proxy objectives. Model sessions make grouped decisions, so thousands of worker starts do not provide thousands of independent agent replications. The reported prices measure the value of information in reward units. Runtime and inference cost may behave differently. Internal file digests support reproducibility and have no independent time stamp. The [methods audit](metareasoning/review/audit.md) predates the exact-size confirmation.
