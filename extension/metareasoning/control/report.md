# A useful midpoint observation can lose to a better initial threshold

We tested a two-decision controller under a shift in search maturity. All methods could use any of four schedules AA, AB, BA and BB. A denotes a broad proposal and B a local proposal. The initial score was quantized into training quartiles. The controller could commit within a quartile or choose a first block and buy one bit of midpoint score before choosing its second block. The bit tested the median for that quartile and first action. Price was 0.001 native units per query, separate from the worker's own greedy decisions. Both strategies had the same proposal budget after handoff.

## Eight transfer tests

Each worker trained on 512 pairs of freshly initialized and prepared states (0 and 240 prior broad moves). We evaluated 1,024 independent starts at three unseen preparation levels (12, 48 and 120 prior moves), sharing random draws across preparation levels. Both evaluation budgets used the same starts. The fitted quartile rules improved on the training-selected fixed schedule in seven of eight tests. Those fixed schedules were chosen on an extreme mixture, so a policy can improve by changing its overall action frequencies alone. In particular, on the 12-proposal Crouzeix test, the best test schedule reached 1.83859, above the trained quartile rule at 1.80368.

| Worker | Proposals | Initial quartiles minus fixed | Paid minus quartiles | Paid query rate |
|---|---:|---:|---:|---:|
| Crouzeix | 12 | +0.02493 | 0 | 0% |
| Crouzeix | 24 | +0.06237 | 0 | 0% |
| 12 circles | 12 | +0.01066 | 0 | 0% |
| 12 circles | 24 | +0.00023 | +0.00830 | 58.89% |
| 26 circles | 12 | +0.00886 | 0 | 0% |
| 26 circles | 24 | +0.01718 | 0 | 0% |
| 32 circles | 12 | +0.00642 | 0 | 0% |
| 32 circles | 24 | +0.01354 | 0 | 0% |

Seven policies selected no new observations even when free. The remaining policy bought observations only in the second quartile, following broad moves with fine moves if the midpoint score exceeded 1.00427. Its net gain of 0.00830 had approximate adjusted limits [0.00674, 0.00989] conditional on training. The quartile gain over the fixed plan was inconclusive on this task. Results use 20,000 paired bootstrap draws over complete starts with Bonferroni correction across 16 contrasts. At price 0.005 all controllers committed immediately.

## Replication with fresh training and test data

We selected the one active case, 12 circles with 24 proposals, then repeated the entire fit and test 32 times. Each replication used 512 new training starts and 256 new evaluation starts. The controller purchased an observation in 31 fits, with mean query frequency 49.58% and net mean 1.191245 in sum-of-radii units. Intervals use paired t statistics on the 32 independent replication means with Bonferroni correction over all three comparisons.

| Comparator | Net gain | Adjusted 95% limits |
|---|---:|---:|
| Initial quartiles | +0.005293 | [0.004080, 0.006506] |
| Permuted observation | +0.001521 | [0.001250, 0.001792] |
| Initial continuous-score threshold | −0.001393 | [−0.002327, −0.000458] |

The permutation control uses the exact expected score under random reassignment within initial quartile and true preparation level. It preserves first actions, query costs and marginal plan counts. Its loss shows that the observation helped match second actions to starts beyond the preparation-level mix. The real-valued initial score, split at one training-selected threshold, still won on average. This result separates two questions. Is a second observation useful under fixed initial information? Can a better encoding of the initial score do even better? Here both answers are yes.

The experiments concern trained policies on a restricted search worker and an artificial maturity shift. The richer initial rule and queried rule use different initial inputs. These comparisons do not bound the value of adding feedback to the continuous-score policy. Prices are hypothetical and do not estimate wall-clock savings.

## Reproduction

Use Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Run from this directory, with two scalar reference workers in ../../autoresearch/loop.py and ../../autoresearch/probes14.py for the unit checks. Regeneration overwrites local outputs.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c design.sha256
python analyze.py
python replicate.py
python -m unittest -v test_control
~~~

For full trajectory regeneration run python generate.py before analyze.py and add --generate to replicate.py. Each study file has training and test arrays of signed scores indexed by budget, stage, shared start and node (initial, A, B, AA, AB, BA, BB). Replication arrays replace budget by replication number. Action files store plan codes 0 to 3 in order AA to BB. In results.csv, size 25 denotes the Crouzeix worker. The best_* columns are descriptive test optima. The initial, real and clock columns are training-selected. The shuffled column is a single permutation in gross units, while the replication uses the exact permutation expectation. The two protocols were specified locally in sequence with no external registration.
