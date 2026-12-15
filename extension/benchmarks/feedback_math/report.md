# Does revisiting the threshold help?

A controller can appear adaptive simply by sorting good initializations into one schedule and poor ones into another. To isolate feedback, we gave the comparator the same bit the online controller sees initially. We allowed it to choose *any* of six clocks independently for each bit value. This finite class contains 36 rules, including every constant clock. It excludes richer information about the initial set.

The worker maximizes the size of a [cap set in five dimensions over the field of order three](https://teorth.github.io/optimizationproblems/constants/4a.html) or an [independent set in the third strong power of the 7-cycle](https://teorth.github.io/optimizationproblems/constants/9a.html). These are finite instances of two problems in the optimization constants table. Each trial starts with one greedy construction and uses five windows of four proposals. A clock gives the number of windows of independent greedy restarts before switching permanently to local repair. Repair removes four random incumbent vertices and refills greedily. Clock 5 means no repair. All six clocks share permutations and a candidate budget. Wall time may differ.

The online rule switches on first reaching incumbent size 37 for cap sets or 28 for the cycle, checking only at window starts. These thresholds were fixed in earlier work. Each initial rule specifies clocks (below, reached) using only the comparison at initialization. Outcomes are integer cardinalities. We used 4,096 fresh starts per task, independent of earlier development and replication cohorts. There was no new fitting or selection of thresholds.

## Inference

For each start form the vector of 36 differences between the online outcome and each initial-only outcome. Independently resample complete rows within each task 10,000 times. Sampling counts of identical rows from a multinomial distribution implements this paired bootstrap exactly in distribution. For each draw take the largest of the 72 bootstrap means minus their respective observed means. Subtract the 95th percentile of these maxima from every observed difference. This gives one approximate simultaneous one-sided 95% lower band covering both tasks and all 36 rules per task. It accounts for searching over these rules after seeing the outcomes. The strongest initial rule in the table is an empirical hindsight comparator. Uncertainty concerns solver seeds on fixed instances with one worker and frozen thresholds.

## Results

The joint half-width is 0.032227 vertices. Only the cap-set result clears the simultaneous band. The strongest initial rule uses three broad windows for starts below threshold on both tasks.

| Task | Online | Best initial pair | Initial mean | Smallest gain | Joint lower endpoint |
|---|---:|---:|---:|---:|---:|
| Cap sets | 37.360840 | (3, 0) | 37.311035 | +0.049805 | +0.017578 |
| Cycle | 28.640625 | (3, 1) | 28.610107 | +0.030518 | −0.001709 |

For cap sets the two policies take the same immediate action on the 640 starts already at threshold. The entire empirical gain comes from the 3,456 starts below threshold, on which online control averages 37.33681 and clock 3 averages 37.27778. For the cycle, online control beats the strongest initial rule on the 3,032 below-threshold starts in the sample (28.62203 versus 28.57850) but trails slightly on the other 1,064 (28.69361 versus 28.70019). These strata describe the mechanism. They are outside the inferential family.

| Task | Clock 0 | 1 | 2 | 3 | 4 | Never |
|---|---:|---:|---:|---:|---:|---:|
| Cap mean | 36.98071 | 37.19580 | 37.27319 | 37.30176 | 37.29858 | 37.28589 |
| Online cap decisions | 640 | 1685 | 854 | 492 | 213 | 212 |
| Cycle mean | 28.24072 | 28.53906 | 28.60303 | 28.59839 | 28.58179 | 28.52808 |
| Online cycle decisions | 1064 | 2112 | 619 | 214 | 60 | 27 |

| Task and policy versus never | Wins | Ties | Losses | Win fraction |
|---|---:|---:|---:|---:|
| Cap online | 797 | 2765 | 534 | 19.46% |
| Cap best initial | 671 | 2855 | 570 | 16.38% |
| Cycle online | 1137 | 2186 | 773 | 27.76% |
| Cycle best initial | 877 | 2637 | 582 | 21.41% |

Against the best initial rule directly, the online policy wins, ties and loses 431, 3416 and 249 times for cap sets and 500, 3230 and 366 times for the cycle. Defining success as attaining the threshold by the end gives a different picture. Online and never agree on this binary outcome for every start. They share all proposals until reaching the threshold, and subsequent proposals cannot reduce the incumbent. Their attainment fractions are 97.68% and 99.85% on cap sets and the cycle respectively. The measured value comes from the terminal size beyond the threshold.

## Reproduction and evidence

Use Python 3.12.14 and NumPy 2.3.5 in this directory. Keep the sibling directory named `math`. The protocol, study script and unchanged worker were hashed first. The online generator stopped at each switch, storing only seed, initial bit and action. Both cohorts' actions were hashed before generating the six sets per start. These are internal integrity checks without independent timestamping or human blinding. Replayed decisions matched all 8,192 recorded decisions. The worker's separate arithmetic checker verifies uniqueness, vertex range and each pair's constraints for all 49,152 constructions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest -v test_feedback
```

The tests replay all construction checks and the full joint bootstrap from the archived rows. For a new run, use an empty directory. The study script refuses to overwrite existing evidence.

```sh
dest=$(mktemp -d)
mkdir "$dest/math" "$dest/feedback_math"
cp ../math/run_math.py "$dest/math/"
cp feedback.py descriptive.py test_feedback.py protocol.md "$dest/feedback_math/"
cd "$dest/feedback_math"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B feedback.py
python -B descriptive.py
python -B -m unittest -v test_feedback
```

The compressed task files hold all six sets per start and the shared broad prefix. The file `summary.json` lists every initial mapping with its mean, difference and lower endpoint. The supplementary `descriptive.json` contains attainment and stratum summaries calculated after generation. These descriptive diagnostics did not affect the frozen analysis. The conclusions concern feedback relative to one initial bit on two finite instances, with no claim about richer initial observations, new mathematical records or asymptotic constants.
