# When is feedback worth acquiring?

[Neural inspection study](inspection/) · [Extended PDF](../preprint/score-policy.pdf) · [Single-price study](joint/) · [Shorter draft](paper/preprint.pdf) · [Methods](theory/theory.md) · [Cap-set confirmation](confirmation/report.md) · [Live agents](agents/README.md) · [Measured costs and ASTRA](../costs/) · [Study index](../README.md)

This directory holds the selective observation experiments. The unit of evidence is a paired change in the terminal outcome of a fixed worker. Reading a signal incurs an assumed price, in the same units as that outcome. The worker still uses its internal observations to operate. No total-compute or record claim follows.

## Check the manuscript

From the repository root run `python extension/metareasoning/paper/check_tables.py extension` to verify 467 printed quantities against the research data. The table checker reconstructs the navigation optima and exact-size comparator. Some other checks compare against earlier summaries. Use `latexmk -pdf -halt-on-error preprint.tex` from paper/ for the signed draft. The scripts architecture.py and decisions.py render the new diagram and the cap-set confirmation plot. Use Matplotlib 3.10.8 for these figures.

## Offline verification

Use Python 3.12 on Linux with dependencies from [requirements.txt](../requirements.txt). From this directory in a fresh working copy run

~~~sh
python -m pip install numpy==2.3.5 scipy==1.17.0
bash verify.sh
~~~

The script verifies local design and evidence digests and runs 41 tests. The sibling autoresearch directory supplies two scalar workers for testing the vectorized geometry and inequality implementations. No model or network service is used for the checks. The [earlier benchmark series](../benchmarks/) has a separate environment and verification script. Internal hashes document consistency, without a trusted timestamp or external registration.

## Results and reproduction map

- **Optimization.** theory/theory.md derives the empirical recursion and finite-sample bound. theory/literature.md describes its relation to metareasoning. Run python frontier.py in theory to recompute the piecewise-linear envelopes. Values in frontier.json maximize on the indicated sample. They are diagnostics. The fitted policies have separate results. Run `python paper/price.py` with Matplotlib 3.10.8 to regenerate the price plot.
- **Cap sets.** See cap/report.md for the first 8,192 test starts and cap/protocol.md for the original analysis. In confirmation run python confirm.py for the stronger 32,768-start comparison. The first contrast in each entry of results.json compares net value to the best assignment based on the exact initial cardinality. The second compares with a repeated threshold at the same price. The stored policy was trained only on the earlier 4,096 starts. The comparator is allowed to optimize retrospectively. The maximum centered bootstrap error over assignments is a sum of maxima within strata, implemented in upper. To regenerate constructions use python generate.py in an empty copy containing the script and the adjacent cap source. It uses three processes and exclusive creation.
- **Transfer.** In transfer run python analyze.py to reuse the cap policy on the cycle bit and compare with a locally fitted rule, the repeated threshold and all 36 initial maps. For fresh trajectory regeneration run python generate_cycle.py in a copy without test.json.gz. Reuse of the cycle threshold is task-specific. See protocol.md and results.json.
- **Navigation.** baby/report.md, methods.md and REPRODUCE.md cover the 3,200 new missions, simulator instructions, prior 8,000-mission sensitivity analysis, price grid and trace format. The raw data are in heldout.npz and inputs. The baseline virtual environment for simulator checks can be made from baby/inputs/requirements.txt.
- **Household games.** household/report.md describes a retrospective analysis of archived text games. In household run python replay.py. There are four unseen layouts. No new data were collected for this part.
- **Mathematical optimization.** control/report.md covers all eight experiments and the 32 paired replications. In control run python analyze.py and python replicate.py. The designs and raw action arrays preserve every failure and tie. Real-valued initial threshold and paid quartile policies have different initial information.
- **Language agent experiments.** See agents/README.md, agents/protocol.md and spencer/protocol.md for the decision and design sessions. In agents run python evaluate.py to replay observations and check every terminal construction, and in spencer run python test_schedules.py to recover the table from stored matrices. The saved session transcripts are the empirical input. Re-running a model is a separate experiment.
- **Review.** review/audit.md is an independent agent's interim methods review written before the stronger confirmation and final matrix results. Its early exact-size check is post hoc. The following 32,768-start experiment has a separate design document.

Regeneration commands can overwrite derived results, so use a fresh working copy. Paired confidence statements condition on the fits unless the study resamples entire independent replications. The nominal levels are local to the families specified in the individual protocols. Prices, schedules and outcome units differ by task.
