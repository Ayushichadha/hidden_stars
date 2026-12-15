# Timing a change of search scale in three geometry problems

The learned rule did not establish an improvement over a tuned fixed time on any of three objectives. The first test had 500 starts per objective. The second used 1,000 fresh starts per objective, the original worker and the original development records. The point estimates on both distance problems changed sign between evaluations. In the triangle problem the learned rule beat the fixed time more often than it lost, yet achieved a slightly lower mean. The size of the losses explains the difference.

## Mathematical tasks

[Novikov et al., AlphaEvolve (2025), Appendix B.8 and B.9, pages 41–42](https://arxiv.org/pdf/2506.13131v1#page=41) supply the problem definitions. This study evaluates a new discrete optimizer and a timing decision. It makes no claims about reproducing AlphaEvolve, improving mathematical records, or solving a continuous optimization problem to optimality.

- B.8 seeks 16 points in two dimensions or 14 in three that minimize the ratio of largest to smallest pairwise distance. For each construction let R be that distance ratio. We maximize 1/R², the smallest squared distance divided by the largest squared distance. This preserves the ordering of configurations. Mean inverse squared ratios and mean raw ratios can rank policies differently, so we also report raw ratios for the frozen decisions.
- B.9 is the Heilbronn triangle problem for 11 points. Search coordinates x,y satisfy x,y ≥ 0 and x+y ≤ 10,000. The map (x,y) → (x/10,000, 2y/10,000) gives a right triangle of area one. Every three-point area after mapping equals its absolute integer determinant of coordinate differences divided by 10⁸. The score is the smallest such area.

For B.8 the search box is [0,10,000] in every coordinate and all coordinates are integers. B.9 uses the integer triangle above. The worker proposes 1,280 moves in five windows of 256 proposals each. It selects one endpoint of a currently closest or farthest pair uniformly over their four endpoint slots, or a uniformly selected vertex of a smallest-area triangle. It uses the first extremal tuple in loop order in case of a tie. Each coordinate receives an independent uniform integer perturbation from −2,000 through 2,000, divided by 1 or 12 for broad or fine distance search, or 2 or 24 for triangle search, truncating toward zero. Coordinates are clipped to the box. Triangle proposals above its hypotenuse are reflected across it. The worker accepts strict improvements using 64-bit integer cross products. Rejected proposals still use budget.

Each start yields six coupled terminal constructions. Switch time k is the number of initial broad windows before using fine perturbations for the remainder. Thus 0 and 5 are the two pure strategies. Resetting the same pseudorandom stream for each k pairs the initial configuration and the proposal draws. The resulting point indices can differ because each strategy acts on its own current extrema.

## Protocol

For task j in the order below the Mersenne Twister seed is 7,000,000 + 10,000j + i, counting j from zero. The original split used i = 0–479 for learning, 480–659 for tuning and 660–1,159 for testing. After examining the first test, we fixed the follow-up design in replication.md and used IDs 5,000–5,999. No tuning used either test set. The replication reconstructs all original decisions from the unchanged development inputs before it generates or scores new examples. The two samples share the worker and fits, and estimate sensitivity to random starts. Neither is a new training replication. The designs are internal records without external preregistration.

The tuned clock maximizes mean tuning utility per task, preferring earlier ties. It switches at 3, 3 and 4 respectively. The reactive policy switches at the first completed window with no more than c accepted moves, otherwise remaining broad. The grid is 0, 1, 2, 4, 8, 16, 32, then always fine and always broad, with first-max tie handling. The chosen thresholds were 8, 8 and 4.

The learned controller uses the current score, number of consecutive rejected proposals, previous window acceptance count and score increment since the previous boundary. Its first acceptance count and score increment are zero. At each eligible boundary t from 0 through 4 it predicts the vector of terminal utility differences between waiting until each later fixed time and switching now. The model is 100 extremely randomized trees, minimum leaf size 20, with seed 450 + 5j + t. It switches at the first nonpositive maximum predicted contrast. The row oracle chooses the best realized utility after inspecting every outcome. It cannot be deployed from the observed search prefix.

## Results

All means are in the task's own higher-is-better units. The last column gives learned minus tuned clock in **millionths of those units**, with paired 95% percentile intervals. Never combine these scales across tasks.

| Problem | Starts | Clock | Learned | Reactive | Row oracle | Gain [95% interval] × 10⁶ |
|---|---:|---:|---:|---:|---:|---:|
| B.8, 16 in 2D | 500 | 0.05967336 | 0.05954796 | 0.05919144 | 0.06195750 | −125.39 [−340.08, 86.27] |
| B.8, 14 in 3D | 500 | 0.18832014 | 0.18813586 | 0.18712094 | 0.19307137 | −184.27 [−619.52, 245.40] |
| B.9, 11 in triangle | 500 | 0.01572345 | 0.01571947 | 0.01545992 | 0.01641483 | −3.98 [−87.12, 75.38] |
| B.8, 16 in 2D | 1,000 fresh | 0.05978499 | 0.05981645 | 0.05969931 | 0.06205258 | +31.46 [−118.74, 180.44] |
| B.8, 14 in 3D | 1,000 fresh | 0.18832014 | 0.18857332 | 0.18753186 | 0.19320472 | +253.19 [−16.73, 523.68] |
| B.9, 11 in triangle | 1,000 fresh | 0.01599401 | 0.01598957 | 0.01563169 | 0.01668494 | −4.43 [−61.70, 50.42] |

Each interval uses 10,000 bootstrap draws of complete starts within a task with fits held fixed. Original analysis used seed 530 + j and replication used 5530 + j. The approximate Bonferroni 98.333% intervals for the three fresh primary contrasts in table order are [−147.47, 215.10], [−75.75, 583.23] and [−75.20, 61.98] in millionths. All include zero. These intervals do not imply equivalence.

| Fresh sample | Higher / lower / tied vs clock | Mean positive contribution × 10⁶ | Mean loss contribution × 10⁶ | Learned minus reactive × 10⁶ [95% interval] |
|---|---:|---:|---:|---:|
| B.8, 16 in 2D | 314 / 301 / 385 | 736.76 | 705.30 | 117.14 [−55.01, 290.97] |
| B.8, 14 in 3D | 207 / 163 / 630 | 1,142.29 | 889.10 | 1,041.46 [611.31, 1,476.73] |
| B.9, 11 in triangle | 322 / 243 / 435 | 236.35 | 240.79 | 357.88 [266.90, 451.11] |

The positive and loss columns divide total gains and absolute losses by all 1,000 starts. In 3D and on the triangle, learned selection outperformed the reactive alternative on secondary contrasts. Neither result establishes a benefit above the tuned clock.

For B.8 the average raw distance ratio fell from 4.101244 to 4.100420 in 2D and from 2.308658 to 2.307276 in 3D. Paired 95% intervals for clock minus learned raw ratio were [−0.004293, 0.005849] and [−0.000183, 0.002927]. We did not retune for this metric. The learned gain in inverse squared ratio was positive in three of five consecutive blocks of 200 starts in 2D and all five blocks in 3D. Triangle gain was positive in two of five blocks. The blocks are a descriptive sensitivity check.

The best individual fresh constructions had squared distance ratios of 13.54103 and 4.43300 and a minimum triangle area of 0.02695089. For context, the AlphaEvolve paper reports squared ratios of approximately 12.88927 and 4.16585 and area above 0.0365. These are comparisons of individual constructions, separate from mean decision quality.

## Reproducibility

Run in this directory using Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. The compiler for regeneration was Debian g++ 14.2.0. Uniform integer draws can depend on the C++ standard library.

~~~sh
export OPENBLAS_NUM_THREADS=1
sha256sum -c design.sha256
sha256sum -c replication.sha256
python analyze.py
python replicate.py
python -m unittest -v test_geometry
~~~

To regenerate the raw samples, add --regenerate to each of the two analysis commands in order. Only the loop bounds of the in-memory replication translation unit change. The source and original input files are unmodified by replicate.py.

The original and fresh archives contain 20,880 and 18,000 terminal configurations respectively. For each zero-based task key the data array axes are start, switch k and record components. The first 20 components hold five successive groups of numerator, denominator, rejection streak and previous acceptance count. Components 20 and 21 give terminal numerator and denominator. All subsequent components are flattened integer point triples with zero z for planar tasks. Independent tests reconstruct pairwise distances from Gram matrices or areas from edge cross products, check all score records against terminal coordinates, validate shared prefixes, test causal decisions, and reconstruct reported means and counts. CSV files retain each chosen switch and JSON files retain task summaries.
