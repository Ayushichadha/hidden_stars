# A switch from restarts to local repair

We studied two finite construction tasks from Terence Tao's [optimization table](https://teorth.github.io/optimizationproblems/). A [cap set](https://teorth.github.io/optimizationproblems/constants/4a.html) contains no three distinct vectors summing to zero in F₃⁵. An [independent set in the third strong power of the 7-cycle](https://teorth.github.io/optimizationproblems/constants/9a.html) has a coordinate of cyclic distance at least two for every distinct pair. In both cases we maximize cardinality. These finite tasks provide controlled decisions about search. We make no claim about improving a mathematical record or estimating the asymptotic constants.

A random permutation of all vertices initializes a maximal set by greedy inclusion. Five windows follow, four proposals each. Broad search greedily constructs a new set from scratch. Local search sorts the incumbent by the next random permutation, drops the first four vertices and greedily refills from that permutation. Only strict improvements replace the incumbent. The clock gives the number of broad windows before switching permanently to local search. Clock five means no switch. Every clock sees identical random permutations at corresponding steps. We match the number of candidate solutions, including one initialization plus twenty proposals. Different candidate generators may use different amounts of CPU time.

We used 256 training, 128 tuning and 512 test seeds per task. The reactive rule switches when incumbent size reaches a threshold. The learned rule fits a separate standardized ridge regression at each window, proceeding backward. Its training target is the terminal size obtained by switching now minus that obtained by waiting one window and then following the already fitted later policy. Waiting past the final decision uses the no-switch outcome. Positive predictions trigger a switch. The features are initial, incumbent and most recent proposal sizes, proposals since last improvement and previous window gain. Prior to the first proposal, the latest size equals the initial size, age and gain are zero. All features come from the shared broad prefix. Training uses in-sample continuation values and may overfit. The independent tuning set selects the best clock, integer threshold from the smallest training incumbent to one above the largest, and ridge penalty in {1,10,100,1000} by mean size. Ties favor the smallest parameter. The selected (clock, threshold, penalty) triples are (2, 37, 1) and (3, 28, 1).

## Original test cohort

| Task | Selected clock mean | Threshold gain [95% interval] | Learned gain [95% interval] | State oracle gain |
|---|---:|---:|---:|---:|
| Cap sets | 37.2656 | +0.1113 [0.0664, 0.1563] | +0.0625 [0.0098, 0.1152] | +0.4023 |
| Cycle | 28.6270 | +0.0469 [−0.0059, 0.1016] | +0.0098 [−0.0039, 0.0234] | +0.3691 |

Intervals use 10,000 paired seed bootstrap draws, conditional on fitting and tuning. Both cap-set rules improved over the tuning-selected clock on this exploratory comparison. Their gains relative to the best test clock shrink to 0.0586 and 0.0098. Neither clears the simultaneous 95% band over six clocks. To form that band we resample complete seed rows 20,000 times and use the 95th percentile of the maximum absolute deviation of the six bootstrap gains from their corresponding empirical means. The direct threshold-minus-learned intervals include zero on both tasks. Hindsight clocks and per-seed oracles use unavailable terminal outcomes.

The frequency effect compares random reassignment of the policy's chosen clocks to the tuning-selected constant clock. The matching effect compares actual assignment to this random reassignment. In expectation the reassigned score equals the dot product of clock frequencies with test-set clock means. On cap sets the threshold rule lost 0.0554 in frequency and gained 0.1668 in matching. On the cycle the corresponding terms were −0.1294 and +0.1763. This decomposition illustrates how useful assignment can be offset by spending too many proposals on local search.

## Frozen replication

We retained the original fits and tuning selections and used 2,048 new starts per task. Before computing counterfactual labels, a separate online implementation generated choices using only the shared restart prefix, stopping each rule at its first switch. We hashed the protocol, inputs and code, then the choices, before scoring. These safeguards are internal and have no external timestamp. Online decisions matched subsequent replay on every start.

| Task | Clock 0 | 1 | 2 | 3 | 4 | Never | Threshold | Learned | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cap sets | 36.9858 | 37.1855 | 37.2627 | 37.2910 | 37.2886 | 37.2793 | 37.3525 | 37.3057 | 37.6406 |
| Cycle | 28.2422 | 28.5449 | 28.5967 | 28.6128 | 28.5850 | 28.5200 | 28.6523 | 28.6323 | 28.9893 |

| Rule | Gain [95%] | Bonferroni 98.75% | Frequency | Matching | Smallest gain vs six clocks | Joint 95% half-width |
|---|---:|---:|---:|---:|---:|---:|
| Cap threshold | +0.0898 [0.0674, 0.1128] | [0.0620, 0.1196] | −0.0710 | 0.1608 | 0.0615 | 0.0400 |
| Cap learned | +0.0430 [0.0161, 0.0703] | [0.0088, 0.0776] | 0.0050 | 0.0379 | 0.0146 | 0.0420 |
| Cycle threshold | +0.0396 [0.0137, 0.0654] | [0.0073, 0.0728] | −0.1343 | 0.1739 | 0.0396 | 0.0425 |
| Cycle learned | +0.0195 [0.0117, 0.0273] | [0.0098, 0.0298] | −0.0143 | 0.0339 | 0.0195 | 0.0444 |

All four primary comparisons with the tuning-selected clock are positive after Bonferroni adjustment. Only the cap threshold clears the secondary simultaneous band over six clocks, applied separately per task and rule. The threshold beats learned control on cap sets by 0.0469 [0.0234, 0.0708] and has an uncertain advantage on the cycle of 0.0200 [−0.0059, 0.0454]. Replication intervals use 10,000 paired draws. These are small gains in expected set size conditional on a fixed search procedure and fits. Seed variation here concerns solver randomness on a single finite instance per task.

## Reproduction

Run from this directory with Python 3.12.14 and NumPy 2.3.5. The five tests verify hashes, seed partitions, online choices, prefix invariance, objective values and every archived construction. The independent verifier decodes vertex IDs and checks every pair using modular arithmetic without the search masks. In total there are 35,328 terminal sets including training, tuning and test data and the new cohort.

```sh
python -B -m unittest -v test_math test_replication
```

Regenerate in an empty directory to preserve the evidence. The replication script refuses to overwrite its outputs.

```sh
dest=$(mktemp -d)
cp run_math.py compare.py replicate.py replication.md test_math.py test_replication.py "$dest/"
cd "$dest"
export OPENBLAS_NUM_THREADS=1
python run_math.py
python compare.py
python replicate.py
python -m unittest -v test_math test_replication
```

The files ending in `.json.gz` store the full evidence, including each schedule's vertex IDs in lexicographic order of vertex labels, online prefix features and test choices. The files `summary.json` and `compare.json` report the original experiment. Each `*_new.json` reports the frozen replication. For a test-selected constant clock the script stores the conditional difference with that particular clock held fixed. Use the joint six-clock intervals for inference after selection.
