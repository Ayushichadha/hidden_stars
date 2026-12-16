# Can adaptive navigation experiments select a better program?

[Protocol](protocol.md) · [Environment loop](navigate.py) · [Every search](raw/searches.csv) · [Held-out success and intervals](raw/summary.json) · [Variance diagnostic](raw/variance.json)

We turned the [BabyAI observation-only worker](../../metareasoning/baby/inputs/worker.py) into a small algorithm selection problem. Its map, target tracking and path planner are fixed. Each program chooses whether to prioritize a door or an unexplored frontier at every action. Four of the eight programs are clocks. The other four use stalled exploration, path distances, alternating time windows or revisits. A visible reachable target always takes priority. A run ends at success or after 40 actions.

Each search receives 72 episodes on one level. Uniform evaluation spends nine on each program. Successive halving tests all eight programs on three missions, keeps four for six more missions each, then keeps two for twelve more each. Decisions use cumulative success and a single random priority ordering for ties. The final leader is exported without access to test outcomes. The [successive halving algorithm](https://proceedings.mlr.press/v28/karnin13.html) is a baseline for fixed-budget best-arm identification.

With **shared** resets the programs face the same missions at each sample index. Uniform selection therefore sees nine distinct reset seeds and halving sees 21. With **separate** resets each program receives a disjoint stream and the experiment sees 72 distinct seeds. Both designs execute the full 72 episodes. The same random priority order and stream permutation are used within a block, with randomized execution order. This makes common random numbers a deliberate part of the experimental design.

## Results

Shared resets lowered the average pairwise variance by 68.1%. They also reduced the gap between apparent and held-out performance in both allocation conditions. Yet the estimated difference in the actual success of the exported program was only −0.033 percentage points. The data allow modest effects in either direction. More precise comparisons between two fixed programs do not guarantee a better decision among eight programs.

None of the four methods reached the 68.984% held-out success of the historical clock. Halving with shared resets gained 0.885 points over a uniform random deployment but trailed that historical clock by 3.372 points. The choice of baseline changes the practical interpretation. The historical clock had access to far more training cases.

| Allocation and resets | Apparent (%) | Test (%) | Gap (points) | CPU per search (ms) | Elapsed per search (ms) |
|---|---:|---:|---:|---:|---:|
| uniform/shared | 72.106 | 65.596 | +6.511 | 884.96 | 890.17 |
| uniform/separate | 82.523 | 65.322 | +17.201 | 873.09 | 877.13 |
| halving/shared | 67.560 | 65.612 | +1.948 | 892.13 | 896.86 |
| halving/separate | 74.851 | 65.951 | +8.901 | 870.74 | 874.63 |
| previous | — | 68.984 | — | — | — |
| random | — | 64.727 | — | — | — |

Apparent success uses all development episodes assigned to the selected program. Test success uses the same number of fresh missions for every program. The gap is apparent minus test success. The timing covers all 72 development episodes, including the controller, resets, planning and simulation. The timer excludes environment setup, warmup, serialization and offline evaluation.

| Paired difference | Mean (points) | 95% bootstrap range |
|---|---:|---:|
| Shared minus separate | -0.033 | [-0.850, +0.752] |
| Shared minus separate, uniform | +0.273 | [-0.778, +1.364] |
| Shared minus separate, halving | -0.339 | [-1.182, +0.446] |
| Halving minus uniform | +0.322 | [-0.236, +0.907] |
| Shared effect under halving minus shared effect under uniform | -0.612 | [-1.667, +0.394] |

Search consumed 338.008 CPU seconds over 27,648 episodes and 730,565 primitive actions. Held-out evaluation consumed 125.791 CPU seconds over 10,240 episodes and 258,838 actions. See the [host and source manifest](raw/manifest.json).

### Why matched missions might help

For two programs the variance of their success difference equals the sum of marginal variances minus twice the covariance. Shared resets can cancel some variation in mission difficulty. The table averages sample variances over the 28 unordered pairs of programs. The separate column uses sums of marginal variances, equivalent to setting covariance to zero. This [secondary diagnostic](mechanism.md) was added during search collection, before holdout. It does not account for discontinuous selection or tie breaking.

| Level | Shared variance | Separate variance | Ratio |
|---|---:|---:|---:|
| GoToObjMazeS4 | 0.1793 | 0.3587 | 0.500 |
| GoToObjMazeS6 | 0.1577 | 0.4813 | 0.328 |
| GoToOpen | 0.1116 | 0.4706 | 0.237 |
| GoTo | 0.1216 | 0.4789 | 0.254 |
| mean | 0.1426 | 0.4474 | 0.319 |

## Scope and interpretation

The unit of replication is a block of four searches. Each level contributes 24 blocks and 320 disjoint test missions. We reused each test mission across all eight programs and evaluated the selected programs by lookup. There are 1,280 distinct test missions and 10,240 test episodes. The number of search decisions does not multiply the number of test missions. The test actions are provided in [the holdout archive](raw/holdout.jsonl.gz).

Intervals use 20,000 paired bootstrap draws. Within each level, resample blocks and independently resample the common test missions. Keep the four conditions together and preserve the same test draw for every program. The primary difference averages the two shared conditions minus the mean of the two separate conditions. Further contrasts are descriptive. All estimates condition on these four tasks and the chosen eight-program menu. The blocked test measures within-level generalization to new resets. Transfer here means application of the same experimental allocation methods to a navigation domain. No model parameters transfer between domains.

The older clock baseline spent 2,400 training missions per level to choose among six clock times. Its selected programs for these levels are frontier, frontier, door and door, respectively. This is a strong pre-existing reference, with zero additional tuning here. It has a much larger historical budget. The random baseline gives the exact average over all eight programs, with no search.

## Audit and replay

Use Linux and Python 3.12. The offline tests require NumPy 2.3.5 and the neighboring BabyAI input directory. From this folder run

~~~sh
sha256sum -c design.sha256
sha256sum -c diagnostic.sha256
sha256sum -c results.sha256
python -m unittest -v test_transfer
python tables.py
~~~

The [search log](raw/search.jsonl.gz) is gzip-compressed JSON Lines, one row per search, ordered as executed. A stage stores the cumulative count per surviving program and all ranked pairs of program ID and wins. Each episode lists program ID, reset seed, success and the primitive MiniGrid actions concatenated as digits. Program IDs follow the order in [the protocol](protocol.md), starting at zero. The [seal](raw/sealed.txt) hashes the uncompressed search log written before any test rollouts. Hashes document file integrity. There was no external preregistration.

For fresh simulator runs, install the pinned [dependencies](../../metareasoning/baby/inputs/requirements.txt) into a new environment. Use an available logical CPU in place of 2. The commands below write into a new directory. The summaries accept either the original JSON Lines or gzip files. Runtime varies by machine.

~~~sh
unset BABYAI_DONE_ACTIONS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python navigate.py search rerun --core 2
python navigate.py holdout rerun --core 2
python analyze.py rerun
python mechanism.py rerun
python validate.py --full
~~~

Run `python tables.py rerun` to print fresh Markdown tables. The last command in the shell block replays the published archive in the simulator. Omit `--full` for a smoke test of the first block per level and a subset of held-out missions. Pass the directory name as an extra argument to check a fresh archive.
