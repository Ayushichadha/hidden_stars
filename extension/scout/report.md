# Can a different decision rule use the same score?

The public seed-0 archive permits an unusually direct comparison. One file contains the score observed before a decision. A second file gives the final answer quality for every possible timing of one replacement. Combining them lets us hold the reasoner fixed and change how its score drives action. A pass-specific rule trained on endpoint differences recovers a small positive point estimate. Almost all of that gain comes from two stretches of the archive. This is an exploratory reuse of previously analyzed records.

## Data and intervention

We use the 400-step seed-0 checkpoint as represented in the public Scout release at commit `72c6354408857fd0fe1f098b1d483774c0db9344`. The inputs are `papers/beyond-the-clock/results/decision_level_metrics.csv` and `experiments/schedule_sweep_k2/per_episode_matrix.csv`. The script pins their SHA-256 digests. The reference threshold of 0.5 produced zero optional replacements in 27,642 decisions over 4,607 episodes. We join the six observations per episode to the six outcomes by episode ID, retaining just the 3,686 episodes with outcomes. All six actions use the same denominator on each episode, for a total of 949,057 valid tokens. No schedule solved any episode exactly.

After the mandatory emission at pass 1, choose precisely one more emission at a pass from 2 to 7. Each trajectory runs for eight passes. Until that emission the policy and the persist-only reference share an action prefix. The replay reads reference features through the chosen pass, then uses the corresponding frozen-clock terminal outcome. This requires deterministic, consistent trajectories with no direct effect of the threshold on the worker before the action. We rely on the archived state checks and shared checkpoint provenance. We did not run the checkpoint again. Schedule selection adds controller computation, which is outside the pass and emission budgets.

For episode i and pass t, let C_it be the final correct-token count under [1,t] and V_i the number of valid tokens. Micro accuracy pools correct and valid tokens before dividing. Macro accuracy averages C_it / V_i over episodes. No rule uses V_i, episode ID, terminal losses, future observations or held-out labels to act. Training fits counts to target the pooled metric. The label oracle takes the maximum count for each episode and breaks ties toward earlier passes. Only the oracle uses evaluation labels to choose an action.

## Fitting a decision rule

1. Divide the ordered reference IDs 0–4606 into eight contiguous parts using NumPy `array_split`. Hold out each part once. Exclude the nearest 110 IDs on either side from training, then intersect both sets with episodes having outcomes. The split is based on original IDs, including gaps for the 921 excluded rows. Neighboring IDs often have the same target size. There are only 467 consecutive runs of valid-token count among 3,686 retained episodes. This local dependence motivates the buffer. It cannot certify disjoint puzzle families since their identifiers are unavailable.
2. Select a fixed comparator by maximizing summed correct counts on the training part, breaking ties toward earlier clocks. Every training part chose [1,5]. A pass-only contrast model with a separate intercept per comparison and the same tie rule makes exactly this choice.
3. At each pass t from 2 through 6, fit the vector of conditional means of C_ij − C_it for all j > t on the training part. At evaluation, emit now if the maximum predicted contrast is nonpositive. Otherwise persist and reconsider at the next pass. Force emission at 7 if necessary. This is a comparison against waiting for each fixed later time. It does not estimate the full value of waiting to collect new information. The policy can still revise its preferred timing after observing another pass.
4. Ridge models use training-standardized predictors, an intercept and a penalty of 100 on the summed squared-error scale. The score model observes only the current learned probability β. The state model observes current cumulative and latest directional cosines, change in cumulative cosine, halt-minus-continue probability and active gate. Dwell is constant within pass. The history model concatenates the five observations from passes 2 through t. The nonlinear model uses the current five features with 128 extremely randomized trees, minimum leaf size 32, all features available per split, no bootstrap and random seed 53017 + t − 2. These are exploratory specifications with no inner tuning. Each pass has its own fitted function.
5. For an exact-budget version of the original decision rule, use the first β > 0.4982 under float32 comparison and force 7 if necessary. This count-calibrated threshold was inherited from the separate original calibration split. It picks 2 on 3,665 episodes and 7 on 21. It differs from the historical policy which allowed multiple or zero optional replacements.

## Results

The interval column reports the central 95% of bootstrapped paired changes in micro accuracy using blocks of 110 original IDs. All differences are percentage points relative to the training-selected fixed clock.

| Rule | Micro % | Macro % | Change | Block interval | Changed action | Better / worse episodes |
|---|---:|---:|---:|---:|---:|---:|
| Training-selected fixed | 52.12058 | 48.82422 | 0 | — | 0 | 0 / 0 |
| Exact-budget trigger | 50.97038 | 46.70159 | −1.15019 | [−1.38542, −0.94401] | 3,686 | 188 / 1,483 |
| Ridge, current β | 52.17263 | 48.84443 | +0.05205 | [−0.00380, +0.13297] | 927 | 50 / 46 |
| Ridge, current state | 52.16536 | 48.83249 | +0.04478 | [−0.04434, +0.16348] | 916 | 53 / 66 |
| Ridge, history | 52.16241 | 48.82918 | +0.04183 | [−0.04618, +0.15925] | 1,222 | 55 / 92 |
| Extra trees, current state | 52.19139 | 48.84613 | +0.07081 | [−0.00754, +0.18457] | 555 | 48 / 24 |
| Label oracle | 52.25566 | 49.22970 | +0.13508 | [+0.05672, +0.24568] | tie-dependent | 281 / 0 |

The score-only model changes 927 timings but improves just 50 episodes (+600 tokens) and harms 46 (−106). The tree model changes 555 timings. Of those, 483 changes leave the count unchanged, 48 add 835 tokens, and 24 lose 163. It selects passes 2 through 7 with counts (0, 1, 1, 3,131, 295, 258). Its 672 net tokens represent 52.4% of the observed 1,282-token gap to perfect timing, despite a gain of just 0.071 percentage points.

### Schedule mix and assignment

Within each held-out part f, uniformly shuffle the chosen passes among its episodes. The expected correct count under this shuffle is exactly the sum over passes of the number assigned to that pass multiplied by its mean correct count across all episodes in f. Summing across f and dividing by total valid tokens gives the expected micro score S. For observed policy score P and fixed score F, write P − F = (S − F) + (P − S). The first term prices the overall mix of clocks. The second measures how much the episode-to-clock assignment adds given that mix. It is descriptive and does not require permutation exchangeability or constitute a significance test.

| Rule | Mix vs fixed (pp) | Assignment vs shuffle (pp) |
|---|---:|---:|
| Exact-budget trigger | −1.149733 | −0.000461 |
| Ridge, current β | −0.038024 | +0.090076 |
| Ridge, current state | −0.045990 | +0.090772 |
| Ridge, history | −0.055795 | +0.097626 |
| Extra trees, current state | −0.018970 | +0.089777 |

The threshold's deficit is almost entirely explained by its preference for early revision. The tree rule has the highest observed net gain even though its assignment term is slightly smaller than that of the score-only rule. It spends less of that benefit on a costly mixture of clocks. The richer rules do not cleanly establish an advantage for richer observations.

### Dependence and limits

Paired percentile ranges use 10,000 draws with replacement from the occupied blocks defined by integer division of the original episode index by width, with NumPy default_rng seed 53017. Each draw samples as many blocks as observed, retaining the paired numerator differences and token denominator within each block. Choices remain fixed. With width 1, the score-only range is [+0.00854,+0.10744] and the tree range is [+0.01985,+0.13066]. With widths 33, 110 or 220, both ranges include zero. These are conditional sensitivity analyses. They omit training uncertainty, overlapping training sets, model selection and dependence beyond block boundaries. The oracle range likewise holds the comparator fixed across draws, unlike the original analysis that reselected the best fixed clock per draw.

The two 110-ID blocks with the largest tree contributions, 2200–2309 and 3410–3519, supply 258 and 417 tokens respectively. The remaining blocks together lose three tokens. The same two blocks supply 488 of the score-only rule's 494 net tokens and 692 of the oracle's 1,282. This concentration is a post hoc influence diagnostic with predictions held fixed. It means that a case for portable decision value requires source-disjoint replication with actual lineage records, new checkpoints and nonzero task success. The results here establish a contrast between rules on this archive, with no claim of a statistically confirmed winner.

## Additional checks

The most influential blocks were chosen after examining the tree results. Removing both blocks from training and evaluation and refitting all eight folds leaves 3,510 episodes and 894,496 tokens. The net differences are 18 tokens for score-only ridge and one token for trees. Removing only block 20 or only block 31 leaves 363 or 229 net tree tokens. In a separate check, choosing among the three original clocks on the other two seeds still leaves the adaptive rule behind for each seed. These checkpoints share evaluation cases.

A feedback ablation repeats the comparison using only the first eligible observation at every pass. The difference between fresh and first-only observations is +0.05258 points for the score, +0.01064 for the state ridge model and +0.02666 for trees. These refits and their block ranges are exploratory. See the paper for all intervals.

## Reproduction

From the Scout repository root, with Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0 as tested, run

```sh
OPENBLAS_NUM_THREADS=1 python extension/scout/replay.py
OPENBLAS_NUM_THREADS=1 python extension/scout/feedback.py
OPENBLAS_NUM_THREADS=1 python extension/scout/robustness.py
python -m unittest discover -s extension/scout -v
```

The script regenerates `choices.csv` (one held-out decision per policy and episode) and `summary.json` (per-fold and per-block checks, schedule counts, both metrics, shuffle expectations and sensitivity ranges). The ten tests cover archive totals, malformed paths and incomplete matrices, buffered holdouts, prefix-only decisions including compulsory stopping, the shuffle identity against enumeration and consistency of saved choices and gains.
