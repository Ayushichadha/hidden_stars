# Which search program should be tried next?

[Protocol](protocol.md) · [Analysis](analyze.py) · [Campaign outcomes](outcomes.csv) · [Paired contrasts](contrasts.csv) · [Per-task results](tasks.csv) · [Extra diagnostics](diagnostic.md)

A research campaign has 32 experiments. Each experiment chooses a short mutation program, runs it and receives the improvement in the objective. The experimenter retains a history of outcomes. Its job is to find **one program that works on further starts** from the same distribution. A particularly good outcome during development may be hard to repeat.

## Results

[Figure of gains and variance ratios](allocation.pdf) · [All controller estimates](summary.csv)

| Seed design and policy | Held-out gain | Best single gain | Development minus test | Search CPU (ms) |
|---|---:|---:|---:|---:|
| paired race | 0.45897 | 1.02419 | 0.02509 | 35.51301 |
| paired fixed8 | 0.44816 | 0.87840 | 0.05811 | 35.84672 |
| paired sweep | 0.43420 | 0.71059 | 0.09861 | 34.87700 |
| paired fixed4 | 0.46757 | 1.03020 | 0.01559 | 34.93355 |
| paired greedy | 0.44286 | 1.13938 | 0.02114 | 36.68236 |
| paired ucb | 0.44897 | 1.10480 | 0.03024 | 36.18022 |
| independent race | 0.43015 | 1.28462 | 0.12390 | 35.65187 |
| independent fixed8 | 0.42512 | 1.25458 | 0.22543 | 35.04985 |
| independent sweep | 0.40996 | 1.26160 | 0.45646 | 35.09828 |
| independent fixed4 | 0.44430 | 1.18665 | 0.07013 | 35.11723 |
| independent greedy | 0.42435 | 1.24500 | 0.05237 | 36.11472 |
| independent ucb | 0.42981 | 1.29367 | 0.10570 | 36.41169 |
| archive | 0.45327 | — | — | — |
| first | 0.44475 | — | — | — |
| hindsight | 0.48419 | — | — | — |

The two planned comparisons are paired race minus independent race, **+0.02883 [+0.02093, +0.03686]**, and paired race minus paired fixed8, **+0.01082 [+0.00504, +0.01719]**. All gains use the task-specific units defined below. Best single gain is the largest of the 32 individual improvements per campaign, averaged over campaigns. A larger best single gain can reflect access to more distinct handoffs.

**The trial that looks best can favor a different design from the program that generalizes.** The largest observed improvement in a paired race was lower by 0.26042 on average [−0.42379, −0.13900] even though the selected program generalized better. Independent trials can find unusually easy opportunities for improvement. This maximum concerns the change from each trial's starting point, not the absolute quality of a final construction.

Pairing increased the average held-out gain under all six policies in this sample. The paired race won 192 blocks against its independent counterpart, tied 115 and lost 77. Restricting the menu to four programs and repeating each eight times yielded the highest observed mean under pairing. Its advantage over the paired race was 0.00860 [0.00446, 0.01303]. This secondary comparison changes both the menu and replication. The archived fixed program also came close to the paired race, trailing by 0.00571 [0.00116, 0.01006] without new trials.

For the common eight-program menu, averaging over race and fixed8 gives a pairing effect of +0.02593 [+0.01831, +0.03341]. The race effect averaged over seed designs is +0.00792 [+0.00260, +0.01326]. The interaction is +0.00579 [-0.00394, +0.01550]. The mean variance of a paired improvement difference was 0.2745 times the corresponding mean for independent starts. The variance calculation uses all 28 unordered pairs of anchors on the common held-out starts. It is a diagnostic for fixed comparisons. It does not account for the full selection algorithm.


## Decision process

The [eight workers](../../autoresearch/loop.py) use restricted versions of AlphaEvolve mathematical objectives. The program menu contains sixteen four-letter strings. Each W or F letter perturbs six coordinates or points in sequence with the worker's wide or fine scale. The worker keeps only improvements. For each trial it scores the initial state once and scores all 24 proposals. A campaign begins with a fixed preparation age, unknown to the controller. Before handoff each fresh start receives 0, 30, 120 or 480 greedy wide proposals. The age is shared across a campaign's development and evaluation cases.

The **race** maintains counts and totals for eight programs. Run two experiments on each program. Keep the four largest mean improvements, give each two more trials, keep two leaders and give them four more each. Recommend the finalist with the highest mean over all eight of its trials. This is successive halving on a fixed menu. Observations determine which programs enter the next round. In contrast, **fixed8** runs four trials per program on the same menu. The broader **sweep** and narrower **fixed4** test sixteen programs twice and four programs eight times, respectively. **Greedy** and **UCB** use the same menu as the race and update after every trial. They open with a complete pass. Greedy then picks the largest empirical mean. UCB adds an exploration bonus scaled by the standard deviation of the first eight rewards. The index is a heuristic because rewards can be correlated across programs and need not be uniformly bounded. All policies break ties by binary index, favoring wide moves.

* **Paired** reuses the same random handoff, coordinate sequence and Gaussian mutations on the kth use of each program. The worker evolves its own solution along that program. The race uses eight distinct handoffs and fixed8 uses four.
* **Independent** assigns each program its own stream of cases. All 32 trials see distinct handoffs. The first program WWWW retains the same stream across both designs. Each policy accesses the same seed for the same program, repetition and design. Algorithms cannot read the stored outcomes of their competitors.

This comparison changes both dependence and the number of distinct examples seen. In paired races, continued programs can be compared on the same starts. Greater replication of surviving programs also means less initial coverage of the menu. The test is a finite allocation problem. It does not measure open-ended invention of optimization algorithms.

## Evaluation

Each of eight workers contributes twelve independent campaign blocks at each of four ages. This yields 384 matched blocks, with all twelve policy and seed combinations in every block. We sealed the 4,608 recommendations and their full trial logs before evaluation. The independent holdout consists of 6,144 starts, sixteen per campaign block. Every holdout row includes the utilities of all sixteen programs, computed by traversing a shared-prefix tree. Selection never uses this tree.

The primary outcome is the selected program's average improvement over its handoff in the holdout. To combine workers we divide by a pre-existing task-specific scale, the mean improvement over all sixteen programs and 128 unprepared fit cases from the earlier worker study. All scales are positive. A gain of 0.01 means one hundredth of that reference improvement. It does not imply a one percent relative gain over a competitor. We then average equally over problems, ages and replicates. The [task table](tasks.csv) retains native signed improvement, with decreases in energy and peak convolution scored positively.

| ID | Objective | Restricted instance |
|---|---|---|
| 2 | Sidon convolution | 32 nonnegative masses, minimize normalized convolution peak |
| 3 | Indicator convolution | 32 nonnegative masses, maximize integral ratio |
| 33 | Thomson energy | 16 unit vectors in three dimensions |
| 34 | Tammes distance | 16 unit vectors in three dimensions |
| 36 | Circle radii | 12 centers in the unit square, conservative wall and half-neighbor radii |
| 39 | Beat the average | Distribution on twelve values |
| 41 | Inscribed hull | 16 unit vectors including four fixed tetrahedral vertices |
| 61 | Ring loading | Six demand pairs, notebook convention of interior cuts |

These tasks were chosen for affordable repeated evaluation and for continuity with [the existing study](../../autoresearch/README.md). The existing study documents public verifier checks on earlier samples. Here the same objectives were evaluated locally, without rerunning upstream notebooks for these new starts. No record claims.

The archive baseline commits to the program with highest average performance on the previous unprepared and 240-step samples weighted equally. The first-read baseline compares the score at the first handoff to their initial-score means, and deploys the best program for the nearest regime. They require zero new development trials, but depend on historical observations and the latter also needs a fresh handoff. Hindsight chooses the best program on each finite test sample. This is an optimistic reference.

## Resources and interpretation

[Resource ledger](resources.json) · [Development host](manifest.json) · [Test host and timing](test_manifest.json)

The 147,456 experiment calls consumed 3,686,400 objective evaluations after handoff. We produced and cached 35,967 distinct development handoffs within the campaign blocks, costing 5,829,957 separate objective calls including initial scores. This permits exact replay with the same input whenever controllers ask the same question. In the held-out trees, shared prefixes reduced scoring to 181 evaluations per start, including the root. The test used 1,112,064 tree evaluations plus 967,680 preparation moves.

Pinned to one logical CPU, the online workers used 161.29 process seconds, controllers and dispatch used 2.86 seconds, and cached handoff generation consumed 306.30 seconds. The full development run used 472.19 CPU seconds and 477.55 elapsed seconds, including overhead such as archiving. Holdout and its archive used 57.32 CPU seconds. The summary table isolates the controller and its 32 paths, excluding the shared cache preparation and later serialization. No timing warmup was removed. These times are descriptive measurements on one host, with other concurrent work.


Intervals use 10,000 paired resamples within each worker and age, retaining all compared methods in a block. A campaign block contains both its development outcomes and its own unseen cases. All ranges are percentile 95% summaries without correction for multiple comparisons, conditional on these eight workers. Selection of workers, schedule menus, preparation settings and archived fit data limits external validity. The campaign block is the resampling unit.

## Inspect or run

Use Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. From this directory, inspect a campaign or run a fresh one.

~~~sh
python replay.py --index 0 --policy race --arm paired
python replay.py --index 0 --policy race --arm independent
python replay.py --index 0 --new-seed 888830000
python -m unittest -v test_allocation
~~~

A campaign index selects the task, age and replicate in protocol order. A new seed runs all policies and prints the requested condition. The tests recompute decisions in every log, audit a sample of live worker paths, compare with the original worker, and reproduce summary estimates from the stored records. For new measurements choose a fresh output directory and an available logical CPU.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=/tmp/allocation-study
python collect.py "$out" 1
(cd "$out" && sha256sum campaigns.jsonl.gz > sealed.sha256)
python holdout.py "$out" 1
python analyze.py "$out"
python variance.py "$out"
python factorial.py "$out"
python resources.py "$out"
python figure.py "$out"
~~~

The optional figure uses Matplotlib 3.10.8. The supplied collection was run on Linux. Processor timing will vary across hosts. To reproduce only the tables from the released logs, run the three table commands (analyze, variance, factorial) with the output variable set to a directory containing copies of campaigns.jsonl.gz and test.npz. The code reads ../../autoresearch/loop.py and the sixteen fit archives listed in protocol.sha256.

## File guide

- [Campaigns](campaigns.jsonl.gz) stores 384 compressed JSON lines. Within each campaign, roots map offsets to signed initial utilities. Each trial records the program index, seed offset from base, and terminal signed utility. The chronological history plus deterministic controller code determines every next decision. CPU and elapsed times are in nanoseconds.
- [Test data](test.npz) contains an array named values with shape 384 × 16 × 17. Each row begins with the handoff score followed by outcomes for programs 0 through 15.
- [Summary](summary.csv) includes standardized test gain, the campaign's largest single gain (discovery), selected program's development mean, optimism (the latter minus selected test gain), and mean resource counts. Counts exclude preparation unless explicitly stated. Missing development columns denote controls outside the trial budget.
- [Paired contrasts](contrasts.csv) subtract b from a. The two protocol comparisons are marked primary. The [factorial contrasts](factorial.csv) and [variance ratios](variance.csv) are secondary. Protocol and archive digests are local consistency checks without an independent timestamp.

## How exceptional was the four-program menu?

After observing the strong result for four programs, we checked all 1,820 menus of that size on the saved evaluation trees. Split each campaign's 16 starts into halves. Select the best average gain in one half and score it on the other, reverse the roles and average the two. This gives each menu 32 comparison trials per fold. The specified menu scored 0.46393, against 0.42268 on average across menus. Only 17 did better. This is a descriptive sensitivity check on already inspected data. Run `python menus.py` to reproduce [the calculation](menus.json).
