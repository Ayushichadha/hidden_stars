# Can a controller match an action to a search state?

We reanalyzed [Astrax's terminal-action archive](https://github.com/Ayushichadha/astrax/blob/195cfee23d1be08528c7f07c66c06c72324a1d95/papers/metacontrol/artifacts/fresh-action-evidence.tar.gz) to separate two effects of changing a policy. One controller might use restarts less often than another. It might also recognize which particular states warrant a restart. Only the second effect requires a useful association between the state and the chosen action within a given task and time. All new analyses are exploratory. The original test outcomes had already been reported when we designed this reanalysis.

## A one-decision benchmark

Three tasks cover two families, packing 26 or 32 circles in the unit square and minimizing a first autoconvolution objective with 64 coefficients. A fixed strategy (moderate for packing, restart for autoconvolution) advances search through 4, 6 or 7 of eight windows. Each seed contributes one state. Each state has three cloned continuations, taking local, moderate or restart for one window and then resuming the fixed strategy. The total budget per branch is 640 worker evaluations. Within each of nine task/window cells, 16 states belong to training and eight to test. The archive provides one outcome per branch with matched random streams. We preserve these partitions. The analysis makes no new optimizer or language model calls.

For packing, the utility is the sum of radii divided by √(n/π). For autoconvolution, it is −64 max(a ∗ a)/(Σ a)². We independently verified all 648 terminal constructions with rational arithmetic on the recorded numbers, checking packing geometry or coefficient validity and recomputing each stored objective before normalization. The archive lacks intermediate trajectories, so this check does not replay the prefixes. For each state i, let Yᵢₐ denote normalized utility centered by subtracting the three-action mean. Centering leaves all within-state comparisons unchanged.

## From predictions to choices

For each cell fit the training mean vector b and a ridge correction f(x). The 16 archived inputs include time, incumbent score, two recent gains, stagnation, option age, previous action and task-specific geometry or shape. Drop columns whose training standard deviation is at most 10⁻¹⁰ max(1, |mean|). Standardize surviving columns with training moments, then regress Y − b on these features with ridge penalty 10. Choose argmaxₐ [bₐ + λ fₐ(x)], breaking ties in archive order. At λ = 0 this is the training-selected task/window policy. At λ = 1 it reproduces the archived state-based ridge comparison.

Choose a shared λ from 0 to 1 by tenths using leave-one-out predictions for all 144 training states. Each prediction excludes that observation from its cell's normalization, feature selection, intercept and ridge fit. One rule minimizes mean squared error across all branches. The other maximizes mean utility of the chosen branch. Both favor smaller λ on exact ties. Refit each cell on its full training data. The procedure uses test outcomes solely for evaluation and hindsight diagnostics.

## Frequency and matching

For cell c let p be the observed fraction of choices of each action, Ȳ the vector of mean test outcomes, and a₀ the task/window baseline. Expected utility under uniformly shuffling the chosen action list across states is pᵀȲ. This gives the exact finite-sample identity

    meanᵢ Yᵢ,π(i) − Ȳₐ₀ = (pᵀȲ − Ȳₐ₀) + (meanᵢ Yᵢ,π(i) − pᵀȲ).
                              frequency             matching

The first term compares action frequencies against the baseline. The second compares the actual assignments with a shuffle preserving those frequencies. This is a descriptive decomposition on the observed cells. A positive matching term can coexist with negative overall gain. A Monte Carlo reference shuffles choices independently within each cell 20,000 times. The reported upper-tail p uses a plus-one correction and tests exchangeability of assignments with respect to outcomes conditional on action counts. It does not test the gain over the task/window baseline. No multiple-comparison correction was applied.

## Results

All gains are in millionths of normalized utility relative to the training-selected task/window policy. Error is test MSE multiplied by 10⁷. The 95% intervals use 20,000 paired percentile bootstrap draws of eight test states with replacement within each cell, averaged equally across cells. They condition on the training sample and selection procedure. The two hindsight rows use test outcomes to select actions, making them infeasible as policies.

| Rule | λ | Error | Changes / 72 | Frequency | Matching | Gain [95% interval] | Shuffle p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Task/window | 0 | 2.906 | 0 | 0 | 0 | 0 | — |
| Ridge | 1 | 3.553 | 25 | −103.23 | −9.59 | −112.81 [−251.04, 15.82] | .574 |
| CV by squared error | .3 | 2.822 | 11 | −23.54 | 45.31 | 21.77 [−55.39, 97.35] | .149 |
| CV by utility | .1 | 2.852 | 3 | 6.84 | 26.85 | 33.68 [0, 78.98] | .199 |
| Best action per test cell | — | — | 24 | 45.96 | 0 | 45.96 | — |
| Best action per test state | — | — | 38 | −103.91 | 310.74 | 206.82 | — |

About 91.5% of the observed ridge deficit comes from changing action frequencies. Shrinkage selected by squared error reduced test MSE by 2.9% relative to time alone. Its choices improved seven outcomes, hurt three and tied one among eleven changes. Utility-selected shrinkage improved two packing-26 states and tied on one autoconvolution state. The zero lower endpoint follows from having no observed losses and very few changes. Unobserved losses remain possible. Neither criterion establishes positive policy value.

The frequency and assignment bootstrap ranges for full ridge are [−229.21, 2.48] and [−85.59, 63.22] millionths. Three of the seven observed improvements under squared-error selection are each smaller than 10⁻¹¹ normalized utility. With a descriptive tie band of 10⁻¹⁰ there are four improvements, three losses and four ties.

The original useful-gain threshold of 200 millionths requires 96.7% of the realized state oracle's gain over the training-selected baseline. With the best action per test cell as comparator, only 160.86 millionths remain. Both quantities depend on this particular set of realized branch outcomes. The oracle can exploit randomness that a controller could never anticipate.

| Task | Ridge gain | Squared-error gain | Utility gain | State oracle gain |
|---|---:|---:|---:|---:|
| Packing 26 | −274.42 | 20.67 | 101.05 | 217.16 |
| Packing 32 | −91.55 | 0 | 0 | 219.26 |
| Autoconvolution 64 | 27.54 | 44.65 | 0 | 184.05 |

For sensitivity to the training set, we sampled 12 of the 16 training seeds without replacement in each cell, refitting all models, baselines and selection rules for each of 500 draws. The test states stayed fixed. The 5th, 50th and 95th percentiles of gain were (−140.35, −57.55, 30.27) for ridge, (−41.41, 0, 35.62) for selection by squared error and (−119.36, −0.89, 33.68) for selection by utility. The corresponding positive counts were 82, 201 and 128 out of 500. These overlapping subsamples probe composition at a smaller training size. They provide neither independent replications nor population confidence intervals.

The one-step design isolates action choice at a fixed time under a specified continuation. It cannot establish the value of controlling several successive decisions, generalization to new search families, or improvement of the latent reasoning model.

## Reproduction

Run from this directory with NumPy. The analysis was executed with Python 3.12.14 and NumPy 2.3.5 independently of the Astrax runtime. Use a checkout of [Astrax](https://github.com/Ayushichadha/astrax/tree/195cfee23d1be08528c7f07c66c06c72324a1d95) at commit `195cfee23d1be08528c7f07c66c06c72324a1d95`. The scripts reject an archive with a different SHA-256 digest.

```sh
archive=../../../astrax/papers/metacontrol/artifacts/fresh-action-evidence.tar.gz
python experiment.py "$archive"
OPENBLAS_NUM_THREADS=1 python sensitivity.py "$archive"
python -m unittest -v test_astra
```

The first command after assigning the path writes `results.json` and `decisions.csv`. The latter records centered utility for each possible action along with each rule's choice. The sensitivity run writes `sensitivity.json`. Both scripts accept `--output DIRECTORY` for separate reruns. The tests cover exact objective checks, the frequency identity by exhaustive permutation, degenerate training features, tie handling, reconstruction of reported results from individual decisions and agreement with the original ridge summary.
