# Does reading fewer scores use less CPU?

This study runs each cap-set controller on its own path. The controller starts with a greedy set, then receives 20 proposals in five windows. At a window boundary it can keep restarting or switch permanently to local repair. Each local repair preserves the incumbent except for four vertices before the greedy refill. The worker always compares scores. The controller can ask whether the best set has at least 37 vertices.

The [original experiment](../../metareasoning/cap/report.md) priced later readings in terminal vertices. Here we measure how much processor time the controller and search actually consume together. The labels 0.01 and 0.03 identify frozen policies learned at those prices. The initial map chooses clock three below 37 and zero otherwise, as selected on training data. The threshold controller reads until it reaches 37 or exhausts the decision windows.

The first bit is direct in every condition. Later reads take one of two forms.

* A **direct** read computes the bit from the incumbent length.
* A **checked** read runs a separate integer feasibility check before returning the bit. Repeated requests recheck even unchanged incumbents. This deliberately expensive interface tests what changes if each release requires a fresh audit.

All paths pay for seed initialization, permutation generation, construction, control, and a final independent feasibility check. Both interfaces use the [same worker and checker](../../metareasoning/cap/run_math.py). Setup, model training, archive access, comparison to saved outcomes and writing logs are outside the timers. Process CPU measures time spent executing on the CPU. Elapsed time also includes scheduling delays. The timers cover the whole search and a second pair of readings just before terminal verification isolates the search portion.

## Timing results

After warming up on 32 disjoint starts, we ran all eight configurations in shuffled order within each of 8,192 shuffled test starts. We pinned Python to one logical CPU. Across 65,536 timed searches the worker made 1,376,256 constructions and 94,060 independent feasibility checks. Timed portions sum to 192.249 process CPU seconds and 193.759 elapsed seconds.

Each entry below is a mean per completed search. Reads exclude the free initial bit. Checks include the final check. Times are milliseconds. Differences subtract the threshold mean in the same mode. Intervals are descriptive 95% percentiles from 10,000 paired bootstrap draws over 128 contiguous groups of 64 starts, preserving all eight measurements together. They summarize variation in this run without multiple-comparison adjustment.

| Access | Policy | Vertices | Reads | Checks | CPU | Elapsed | CPU difference [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|
| Direct | Initial map | 37.30676 | 0 | 1 | 2.680 | 2.703 | −0.036 [−0.051, −0.022] |
| Direct | Threshold | 37.36755 | 1.584 | 1 | 2.716 | 2.734 | Reference |
| Direct | Learned 0.01 | 37.35986 | 1.054 | 1 | 2.704 | 2.725 | −0.012 [−0.026, +0.002] |
| Direct | Learned 0.03 | 37.35327 | 0.844 | 1 | 2.689 | 2.714 | −0.027 [−0.042, −0.012] |
| Checked | Initial map | 37.30676 | 0 | 1 | 2.676 | 2.698 | −0.901 [−0.963, −0.843] |
| Checked | Threshold | 37.36755 | 1.584 | 2.584 | 3.578 | 3.602 | Reference |
| Checked | Learned 0.01 | 37.35986 | 1.054 | 2.054 | 3.270 | 3.295 | −0.308 [−0.351, −0.267] |
| Checked | Learned 0.03 | 37.35327 | 0.844 | 1.844 | 3.154 | 3.182 | −0.423 [−0.469, −0.382] |

## Interpretation

The policy trained at 0.01 requested 33.45% fewer later scores than the threshold rule. With direct reads, mean CPU time fell just 0.43% and its difference interval includes zero. With a fresh check per paid read, the measured reduction was 8.60%. As an exploratory contrast, switching the interface changed the CPU difference by −0.296 ms [−0.343, −0.252]. Both controllers still performed 21 constructions per start. They also used different mixes of restart and repair windows, so the direct contrast includes differences in worker costs.

The threshold controller scored highest. The learned 0.01 policy averaged 0.00769 fewer vertices per start, and we have no equivalence result. The initial map was fastest and returned smaller sets. Choosing among them requires a value for the extra vertices relative to time.

We reused test starts with known outcomes for this cost experiment. We checked every path against the previously saved switch time, observations and terminal construction. The utility values therefore test implementation fidelity. They supply no independent replication. The two implementations establish conditional costs on one machine. A cached verifier, network release, alternate search worker, or different load could change the comparison. Neither mode estimates model inference costs, energy or billing.

## Reproduce

From this directory use Python 3.12 and NumPy 2.3.5. The archived timing replay checks the manifest, regenerates the assignment order, checks observations, counts and outcomes, and reproduces the paired summaries. The live smoke test instruments worker and verifier calls on a subset.

```sh
python -m unittest -v test_worker
```

To collect new timings on Linux, choose one logical CPU available to your process. Run in a clean copy because these commands replace the timing log, manifest and summary. Runtime values will differ across runs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 1 python measure.py
python summarize.py
python -m unittest -v test_worker
```

The [protocol](protocol.md) describes the design. The [manifest](manifest.json) gives machine details and SHA-256 hashes of the protocol, timing script, upstream inputs and log. The [compressed CSV](paths.csv.gz) has one row per search in execution order. Each block is one seed, each order is a position within that seed, and the clock counts broad windows. Histories use 0 and 1 for observed bits and a dash for a skipped reading in a learned policy. The initial rule logs only its first bit. Time columns are integer nanoseconds. The [summary](summary.json) records means, switch distributions, paired differences and intervals.
