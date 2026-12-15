# From score reads to measured computation

[Paper](../metareasoning/paper/preprint.pdf) · [Session-level results](live/results.csv) · [CPU comparisons](matrix/cpu_envelope.csv) · [Offline verification](verify.sh)

Can feedback make a search more efficient? It depends on what the worker already knows and what it does with that knowledge. The original [metareasoning study](../metareasoning/) prices observations in units of reward. This follow-up measures resources directly. We keep the measurements separate from the assumed prices.

![Measured CPU for fixed and stopped search and paired score differences for ASTRA](../metareasoning/paper/costs.png)

## Where the evidence leads

* **Stop when success is certified.** A [known covering-code bound](proof/) guarantees that no 10 × 10 sign matrix exceeds discrepancy four. On 4,096 starts the [all-witness search](matrix/) saved 68.4% of CPU by stopping there. It preserved the primary score but worsened a secondary tie-break on 42.8% of starts.
* **Give the clock the same average CPU budget.** On 2,048 further paired starts we timed 18 fixed alternatives separately. The all-witness rule scored 1.1321 at 514 μs against 0.9321 for the best empirical randomized clock using either tactic. For the one-witness rule the same comparison was 0.9166 against 0.9174. The two measured budgets differ. See [individual endpoints](matrix/cpu_endpoints.csv) and [mixture weights](matrix/cpu_envelope.csv).
* **Check the cost of a read.** The [cap-set timing study](worker/) ran 65,536 searches. At the .01 training price, 33.45% fewer later reads than a threshold rule yielded an inconclusive 0.43% CPU reduction with direct access and an 8.60% reduction with fresh verification. The learned rule gave up 0.00769 vertices per start on average.
* **Separate agent feedback from trial count.** In [40 live ASTRA sessions](live/), all agents made four proposals. Offering scores improved the observed average by 0.0216, with a block bootstrap range of [−0.0101, 0.0506] and paired randomization p = 0.176. A simple informed strategy exceeded all four group means. The trial count stayed fixed while the mix of expensive search operations changed.

## Reproduce

From the repository root use Linux, Python 3.12 and NumPy 2.3.5. No API key, model access or downloads are needed after dependency installation.

~~~sh
python extension/costs/proof/check.py
bash extension/costs/verify.sh
~~~

The first check needs only the standard library. The full command includes it, runs 17 tests and replays the session proposals and held-out scores. Each study links its raw logs, protocol and instructions for new measurements. To redraw the figure, run `python extension/costs/plot.py` with Matplotlib 3.10.8. A fresh run can differ in timing and in the choices made by live agents.

CPU, elapsed time, call counts and visible reference tokens answer different questions. The studies give no measure of provider-side inference time, billed tokens, GPU cost, energy or fees. Measurements are host-specific. No results were submitted to a leaderboard.
