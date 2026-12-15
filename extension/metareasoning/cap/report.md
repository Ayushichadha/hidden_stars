# When to read the score in cap-set search

A policy that paid to read a binary progress signal gained **0.03878 net vertices** over the strongest of 36 initial assignments on 8,192 fresh starts. The approximate simultaneous one-sided 95% lower limit was **0.01839**. The learned policy used **33.45% fewer paid observations** than repeatedly reading until the switch. Its mean net value trailed that threshold rule by 0.00239, with a lower limit of −0.02278. We cannot establish superiority or equivalence to the threshold rule.

## Experiment

The worker maximizes cap-set size in five dimensions over the field of order three. It starts with one greedy set, then makes five windows of four proposals each. A clock from zero to five gives the number of windows of fresh greedy restarts before switching permanently to local repair. Repair removes four vertices and refills greedily. Clock five continues restarting until the end. The incumbent changes only on a strict improvement. All six clocks on a start use the same permutations. An independent integer verifier checked all 49,152 test constructions.

At the beginning of each window the signal indicates whether the incumbent contains at least 37 vertices. The first reading is free. Each later reading costs c in terminal vertex units. The underlying search worker still uses scores to compare candidates. We charge for releasing the bit to a controller. All deployed policies spend 20 proposals after initialization. Savings concern signal requests, with no inference about actual runtime.

## Empirical decision rule

The training data consist of the 4,096 rows from the previous cap5 feedback experiment. Each trajectory contains all six possible terminal sizes and the broad-search history. A later reading before the switch is therefore observable under any schedule still using restarts. No counterfactual modeling is required for this action set.

For each observed history, collect training rows with that history. At each time before buying the bit, compute the best total value among three alternatives.

1. Switch now, taking the sum of terminal sizes at the current clock.
2. Skip this reading and continue for one window with the same rows.
3. Pay c per row and split the rows on this bit. In each resulting group choose the better of switching now and continuing for one window.

At clock five the only option is to finish. The free initial observation creates two separate starting groups. Backward induction optimizes this empirical objective because every allowed choice is enumerated and the two post-observation groups can act independently. Ties favor switching, then waiting, then buying. A fixed-price terminal commitment to a future switch can also be implemented by waiting without querying until that clock.

At the primary price 0.01, the fit switches immediately if the initial bit is one. Otherwise it skips the next reading, buys at window two, then at window three only if still below threshold. It switches upon a positive reading and skips window four if still restarting. Test switch counts for clocks 0 through 5 were 1,278, 0, 5,193, 838, 0 and 883.

## Results

The strongest test assignment uses clock four when below threshold and clock zero otherwise, averaging 37.31055. The training-selected initial rule uses clocks three and zero, averaging 37.30676 on test starts. The earlier threshold rule checks at every decision up to the switch and achieves 37.36755 with 1.58386 paid observations on average. Its gross gain over every initial assignment replicated, with minimum gain 0.05701 and simultaneous lower limit 0.03662.

| Imposed price | Gross mean | Paid reads | Net gain vs strongest initial | Net gain vs repeated threshold |
|---:|---:|---:|---:|---:|
| 0 | 37.36487 | 1.47607 | +0.05432 | −0.00269 |
| 0.005 | 37.35986 | 1.05408 | +0.04405 | −0.00504 |
| **0.01** | **37.35986** | **1.05408** | **+0.03878** | **−0.00239** |
| 0.02 | 37.35986 | 1.05408 | +0.02823 | +0.00291 |
| 0.03 | 37.35327 | 0.84399 | +0.01740 | +0.00791 |
| 0.05 | 37.35327 | 0.84399 | +0.00052 | +0.02271 |
| 0.10 | 37.30676 | 0 | −0.00378 | +0.09760 |

Only the primary price and gross threshold replication enter the joint inferential family. The other prices illustrate the tradeoff. The net advantage over every initial assignment diminishes as readings get more expensive. When queries cost 0.10, the learned policy reverts to its training-selected initial rule.

As a descriptive sensitivity check, flipping later observations independently at 10%, 25% and 50% without retraining reduced net gains over the strongest initial rule to +0.02448, +0.00625 and −0.02196. The initial bit remained clean.

The approximate band uses the 95th percentile of the maximum centered error across all 73 contrasts in each of 20,000 paired bootstrap resamples. Each draw resamples entire starts, including all schedules. This addresses generalization to new seeds conditional on the fitted policy and this problem. A different worker, signal or training sample could change the result. The primary price was chosen after inspecting the training policies. File hashes are local integrity checks without external timestamps.

## Reproduction

Use Python 3.12 and NumPy 2.3.5 in this directory. All dependencies and data apart from Python and NumPy are supplied here. The tests recompute the fit, all checks and the simultaneous bound, and compare with stored outputs. They also verify that unread observations cannot affect decisions and that the dynamic program agrees with an independent exhaustive calculation on small examples.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c plan.sha256
python -m unittest -v test_cap
~~~

For full regeneration in a clean directory, use the following commands.

~~~sh
dest=$(mktemp -d)
cp protocol.md plan.sha256 run_math.py train.json.gz policy.py generate.py analyze.py test_cap.py "$dest/"
cd "$dest"
python generate.py
python analyze.py
python -m unittest -v test_cap
~~~

The original worker is copied verbatim from benchmarks/math/run_math.py. The training rows are copied from benchmarks/feedback_math/cap5.json.gz. All test schedules, prefixes and constructions are in test.json.gz. In decisions.json.gz, histories store 0 or 1 for observed bits and a dash for skipped readings. In policies.json an exclamation mark indicates a decision immediately after reading. results.json orders initial assignments lexicographically by clocks below and at threshold. The numbered seeds and frozen procedure are documented in protocol.md.
