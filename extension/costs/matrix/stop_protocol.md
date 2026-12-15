# Follow-up after the deadline experiment

The deadline experiment only produced terminal discrepancies of 2 and 4. Motivated by this observation, stop the first time an already computed discrepancy reaches 4. This threshold is chosen after inspecting that first experiment. It is not a proof of optimality. Measure the effect on unpenalized score, evaluator calls and actual CPU. Stopping may sacrifice the secondary objective of fewer minimizing witnesses, so also tabulate changes on this metric.

Test W and T separately on 4,096 fresh starts from seed 146100000, after 32 warmups from 146090000. Randomize the four jobs (W and T, with and without stopping) within each seed. Use the native uninstrumented baseline and charge the stopping controller all overhead. Reuse 64 contiguous blocks for descriptive paired intervals. Also bound the probability of a primary loss if no losses are observed using a one-sided exact 95% binomial interval for each tactic separately.
