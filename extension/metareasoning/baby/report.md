# When do two navigation bits justify another observation?

On 3,200 fresh BabyAI missions the selective controller chose zero paid observations at the prespecified price of 0.005 success units per reading. It made exactly the same decisions as its initial-only counterpart. This result can be explained directly from the training sample.

We recorded a [design](protocol.md) before new simulation and used 2,400 prior training missions per level. There was no tuning. We ran six switch schedules per new mission, totaling 19,200 trajectories. See [methods](methods.md) for the irreversible switch, observation bits and empirical dynamic program. The price is hypothetical. The worker always receives its native observations. Only the supervisor's access to summary features changes.

## Fresh test results

| Controller at 0.005 | Solved | Paid readings | Net utility per 100 missions |
|---|---:|---:|---:|
| Training-best time per level | 2,121 | 0 | 66.2813 |
| Initial bits | 2,108 | 0 | 65.8750 |
| Always read until switch | 2,103 | 2,221 | 65.3717 |
| Selective sensing | 2,108 | 0 | 65.8750 |
| Selective with shuffled later bits | 2,108 | 0 | 65.8750 |

The primary paired contrast against initial bits is identically zero. An interval of [0, 0] is mechanical for those fitted policies. It cannot establish a population equivalence result for the policy classes. The selective policy's net difference against forced readings is +0.503 percentage points [0.290, 0.726]. Its difference against the training-best time is −0.406 points [−1.094, 0.281]. These secondary ranges are descriptive 95% paired percentile bootstrap intervals over 10,000 draws stratified by the four levels, conditional on training. All 13 fewer successes relative to the clock came from GoToObjMazeS6. The same fitted policy on the older 8,000-mission archive made zero queries at this price and tied the initial rule at 5,218 successes.

## What if observations were cheaper?

| Price | Selective readings | Selective successes | Shuffled successes | Selective net gain over initial bits in points |
|---|---:|---:|---:|---:|
| 0 | 456 | 2,106 | 2,107 | −0.0625 |
| 0.001 | 456 | 2,106 | 2,107 | −0.0768 |
| 0.0025 | 164 | 2,107 | 2,106 | −0.0441 |
| 0.005, 0.01, 0.02, 0.05 | 0 | 2,108 | 2,108 | 0 |

At zero price, 313 missions received at least one later reading. The rule rescued three and lost five compared with the initial-only rule. At 0.0025, it queried 104 missions and rescued one while losing two. The shuffle uses one permutation per boundary within level and initial symbol among active missions. Its tiny differences do not establish that the signal has no value. The always-read and free selective policies optimize the same training success but can choose different tied solutions.

## Exact empirical break-even prices

As a post hoc diagnostic we computed the greatest excess success count per paid reading over the best initial assignment. Let C denote that assignment's success count, H the policy's success count and Q its total number of paid observations. The largest price allowing strict improvement is bounded by the nonnegative critical price max(0, max over Q > 0 of (H − C)/Q). At the threshold no policy strictly improves on the initial optimum.

Starting at price zero, maximize H − price × Q by dynamic programming. If the optimum is C, stop. Otherwise update the price to (H − C)/Q for the maximizing policy. Every update strictly increases the price and is a feasible ratio. Finitely many distinct policies imply termination at the exact threshold. The implementation scales counts to integers at each step. This is the standard fractional optimization method of [Dinkelbach (1967)](https://doi.org/10.1287/mnsc.13.7.492).

| Level | Training threshold | New sample threshold | New best fixed | New best initial | New best history | New hindsight |
|---|---:|---:|---:|---:|---:|---:|
| GoToObjMazeS4 | 1/221 | 2/137 | 658 | 658 | 661 | 751 |
| GoToObjMazeS6 | 1/828 | 2/657 | 497 | 498 | 500 | 596 |
| GoToOpen | 0 | 0 | 500 | 500 | 500 | 593 |
| GoTo | 0 | 4/475 | 466 | 466 | 473 | 570 |
| Total | | | 2,121 | 2,122 | 2,134 | 2,510 |

All training thresholds fall below 0.005. The test thresholds and all four final columns optimize retrospectively on the new outcomes. Even with this advantage, the best history adds 12 successes over the best initial assignment, while hindsight adds 389 over the best fixed schedule. The variation between empirical thresholds across samples highlights sensitivity to a few favorable outcomes. These thresholds supply no guarantee for new missions.

See [reproduction details](REPRODUCE.md), [fresh summaries](new.json), [archive reanalysis](reanalysis.json) and [diagnostic values](ceiling.json).
