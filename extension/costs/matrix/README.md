# The price of scanning every minimizing witness

[Protocol](protocol.md) · [All comparisons](summary.csv) · [Host and checksums](manifest.json) · [Raw measurements](samples.npz) · [Original implementation](../../metareasoning/spencer/trial.py)

## Findings

Under equal evaluation counts, W achieves substantially higher normalized discrepancy. Its score advantage over T shrinks from 0.2251 [0.2064, 0.2439] with eight moves to 0.0775 [0.0634, 0.0917] when the worker has 400 μs after initialization to finish scoring its proposals. The cost of W remains higher under that cutoff because its in-flight proposal takes longer to complete.

| Regime | Tactic | Score | Mean timely moves | Total CPU (ms) | Total wall (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Eight moves | W | 1.1383 | 8.000 | 2.602 | 2.603 |
| Eight moves | T | 0.9132 | 8.000 | 0.898 | 0.899 |
| 400 μs | W | 0.8211 | 1.836 | 0.721 | 0.722 |
| 400 μs | T | 0.7436 | 3.714 | 0.606 | 0.607 |

With eight moves, the S1 pilot schedule WWWWWWWT uses 293 μs less CPU on average than W [263, 324]. Its score difference is +0.0034 [−0.0021, +0.0089]. The interval spans small effects in both directions. These are conditional measurements of selected schedules across 2,048 paired starts. Additional sessions would be needed for a claim about the agents that wrote them.

## A stopping rule with measurable savings

[Follow-up protocol](stop_protocol.md) · [Controller](stop.py) · [Results](stop.csv) · [Manifest](stop_manifest.json) · [Raw measurements](stop.npz)

The first experiment produced terminal discrepancies of two and four. We therefore tested a simple decision on **4,096 separate paired streams**. Stop the first time the already computed discrepancy reaches four. This choice depends on the exploratory result above. A fresh benchmark compared the rule against each tactic's original uninstrumented eight moves and charged all stopping overhead. Mean CPU includes initialization, and the benchmark randomized the order of the four jobs within each stream.

| Tactic | Full → early calls | Full → early CPU (ms) | Mean CPU saved (ms), paired 95% interval | Score in both conditions | Worse tie-break |
| --- | ---: | ---: | ---: | ---: | ---: |
| W | 9 → 5.353 | 2.635 → 0.833 | 1.803 [1.753, 1.852] | 1.1363 | 1,754 (42.8%) |
| T | 9 → 7.669 | 0.920 → 0.801 | 0.119 [0.107, 0.132] | 0.9084 | 746 (18.2%) |

W saved 68.4% of mean CPU while eliminating 40.5% of evaluations. T saved 13.0% of mean CPU. No primary discrepancy changed on any start. Assuming independent streams, zero losses gives a one-sided 95% exact upper loss-probability bound of 1 − 0.05^(1/4096), or 0.0732% rounded up, for each tactic separately. Four is an empirical stopping target. A higher discrepancy could be missed on other inputs. Early termination often leaves more minimizing witnesses, so a user who values that secondary criterion incurs a real tradeoff. The measured savings apply to this worker and this primary objective. The controller requires no model call or additional evaluation.

## Could an independent timer do as well?

[Clock comparisons](clock.csv) · [Computation](clock_control.py)

As a post hoc control, choose an evaluation count before seeing the matrix, independently of search progress. We match the mean call count of early stopping, including the initial evaluation. Each stored full trace gives the score at every possible cutoff. Averaging over every trace and the clock probabilities exactly integrates the clock randomness. CPU use is unconstrained in this comparison.

| Tactic | Adjacent counts | Probability of longer run | Clock score | Early minus clock, 95% interval | Best counts | Best clock score | Early minus best |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| W | 5, 6 | 0.3525 | 1.0261 | 0.1102 [0.1035, 0.1168] | 5, 6 | 1.0261 | 0.1102 |
| T | 7, 8 | 0.6694 | 0.8530 | 0.0554 [0.0503, 0.0605] | 1, 9 | 0.8635 | 0.0449 |

For the adjacent comparison, a delete-one-block jackknife recomputes the matched probabilities in each replicate using 64 consecutive blocks and a t critical value with 63 degrees of freedom. The last columns give the best empirical clock fitted directly on these data. Maximizing mean score under one expected-count constraint is linear in the nine mixing probabilities. At an extreme point the unit-sum constraint and possibly the active budget constraint leave at most two positive probabilities. Enumerating all feasible single lengths and budget-saturating pairs therefore suffices. T's best empirical clock spends nine evaluations with probability 0.83368 and one otherwise. These best-clock gaps are descriptive. The comparison keeps each tactic fixed and excludes strategies that observe instance features.

## Matching measured CPU

[Protocol](cpu_protocol.md) · [Raw data](cpu.npz) · [Manifest](cpu_manifest.json) · [Timed endpoints](cpu_endpoints.csv) · [Envelope results](cpu_envelope.csv)

To match mean CPU directly, we ran both stopping rules and every fixed count from one to nine for each tactic on 2,048 new paired streams. Each fixed count ran independently and incurred its full startup cost inside the worker. We gave each mixture a budget equal to its comparator's measured mean process CPU, including initialization. For any mixture, the CPU and score are the corresponding weighted empirical means. We ignored the cost of choosing an endpoint, which favors the controls. W4 denotes four total evaluations, including the starting point.

| Stop rule | CPU (μs) | Score | Allowed fixed endpoints | Best mixture | Probability of costlier endpoint | Best score | Stop minus best, bootstrap range |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| W | 513.62 | 1.1321 | W | W4, W5 | 0.0485 | 0.9321 | +0.2001 [0.1800, 0.2238] |
| W | 513.62 | 1.1321 | W and T | W4, W5 | 0.0485 | 0.9321 | +0.2001 [0.1800, 0.2232] |
| T | 486.49 | 0.9166 | T | T1, T9 | 0.8915 | 0.8861 | +0.0305 [0.0058, 0.0448] |
| T | 486.49 | 0.9166 | W and T | W3, W4 | 0.8962 | 0.9174 | −0.0008 [−0.0289, 0.0231] |

W's stopping advantage persists against the pooled controls. For T, allowing the fixed policy to use W eliminates the observed advantage. The pooled policy chooses one pure tactic and a length before seeing the matrix. More general schedules with different moves within a search remain outside this comparison.

The empirical envelope uses the same two-endpoint argument with CPU replacing evaluation count. Each of 5,000 paired bootstrap resamples draws 64 contiguous 32-start blocks with replacement and recomputes the budgets and best mixtures. The table shows central 95% ranges for these in-sample differences. These ranges characterize sensitivity to the sampled starts and local timing variation. They give no guarantee across hosts or future runs. Mean W9 CPU was 1.507 ms here, versus 2.635 ms in the earlier stopping experiment. Compare times within runs. The matched budget is an average across starts, allowing substantial per-instance variation.

## What the clocks measure

Each search maximizes the minimum infinity norm of the signed row sums of a 10 × 10 sign matrix, scaled by √10 in the denominator. The optimizer breaks ties in favor of fewer minimizing sign vectors. Each score evaluation examines 512 representatives of the 1,024 sign vectors by symmetry. A separate check enumerates all 1,024 on every retained matrix outside the timing loop. W scans all minimizing witnesses and votes on a flip. T targets a single witness. L flips a random entry, D flips two and R draws a fresh matrix. The agent schedules came from the [previous four sessions](../../metareasoning/spencer/results.csv).

The outer clock covers generating the random tape, the initial evaluation, each move, scoring, bookkeeping and constructing the returned trace. The inner CPU allowance starts when the initial score is ready. Both deadline-study arms run the same instrumentation, including a process clock read before each proposal and after each score. No process startup, importing, disk I/O, training, independent verification or model inference is charged. Each deadline-study job uses the unmodified search function, with its evaluator and plan iterator wrapped in a meter.

The 400 μs setting enforces a cutoff for **score eligibility**. The worker starts a move only if time remains and accepts its result only if the score arrives by the cutoff. An in-flight move runs to completion. Late scores are replaced by a sentinel strictly worse than any valid score, leaving the incumbent unchanged. We charge the full cost including any overrun. Thus schedules have equal opportunity windows but different realized costs. Deadline 0 denotes the eight-move benchmark without a cutoff.

## Reproduction

Run these commands from this directory under Linux with Python 3.12 and NumPy 2.3.5.

~~~sh
python test_costs.py
python test_cpu.py
python measure.py /tmp/spencer-new --core 2
python measure.py /tmp/spencer-new --summarize-only
python stop.py /tmp/spencer-new --core 2
python clock_control.py /tmp/spencer-new
python cpu_collect.py /tmp/spencer-new --core 2
python cpu_envelope.py /tmp/spencer-new
~~~

Choose an available core on your machine. Use a fresh output directory. Exact times and which evaluations finish by the cutoff will vary. Tests recompute the published summary without retiming. Use a separate process because instrumentation temporarily wraps the global evaluator.

The compressed log has shape (2,048 starts, 20 jobs, …) in manifest job order. Each row of `order` gives the permutation in which those jobs actually ran. The final axis of `rows` contains process CPU ns, elapsed ns, evaluator calls including initialization and late calls, late flag, unscaled terminal discrepancy and negative minimizer count among the 512 representatives. The `times` array records cumulative process CPU ns when each of nine possible evaluations finished, zero padded. The `matrices` array stores every terminal sign matrix. Summary values are means except the 95th percentile column and interval endpoints. The signed comparisons subtract the indicated schedule from W within regime and start. Contiguous blocks account approximately for local timing dependence. The intervals omit cross-machine variation and long-range contention.

The follow-up log uses 4,096 starts by four jobs. Its rows omit the late flag and store process CPU ns, elapsed ns, call count, final unscaled discrepancy and negative minimizer count. Call count equals the length of the evaluator trace, one per scored matrix. The `scores` array stores all incumbent discrepancies padded with zeros. The tests check every early trace against the first-hit prefix of its paired full trace and verify all saved terminal matrices independently.

The CPU comparison log follows the same format as the early-exit follow-up with 2,048 starts and 20 jobs. In its manifest a count of zero denotes the adaptive rule. Tests verify every retained matrix, every prefix and first-hit decision, and a supporting line for each of the four empirical optima.
