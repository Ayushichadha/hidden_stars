# Does changing the search strategy help a BabyAI navigator?

The learned controller solved 1,263 of 2,000 held-out missions. Per-level fixed clocks selected on tuning seeds solved 1,290. Despite the 247 additional cases available to a hindsight oracle over the tuned clocks, the learned controller rescued only 54 and lost 81. The net difference was −1.35 percentage points with paired 95% interval [−2.50, −0.25]. This result concerns four specified generators, the worker below and a custom 40-action limit.

## Environment and measurement

We used MiniGrid 3.0.0 through Gymnasium 1.4.0. The four unmodified BabyAI environments and their IDs appear in the results table. Each is a partially observed room maze with a mission to face a specified object. The two GoToObjMaze variants use a single object in rooms of size four or six. GoToOpen and GoTo place 18 objects across rooms of size eight. GoToOpen starts with open doors. We use the native mission verifier and count positive terminal reward by 40 primitive actions, with early termination on success. The cutoff is our experimental resource constraint. We make no comparison to published scores at native deadlines.

The worker receives only the mission, 7 by 7 egocentric image and direction. It parses the final two words as color and type. Starting with its origin at (0,0), it rotates observations into a common frame using the compass and updates its position after traversing known empty cells or open doors. It remembers discovered objects and openings, and toggles closed doors before attempting to enter. No global map, simulator pose, native planner, held-out outcomes or seed is provided as a feature. The level identity is available through separate model fitting and rule selection per environment. This is a navigation-control study with a hand-coded language parser.

At every primitive action, a breadth-first search on known cells identifies a route to a matching object if possible. Otherwise the initial priority is to approach an observed boundary adjacent to an unknown cell. A switch permanently prioritizes an uncrossed door over the frontier. If only one route type is available, both policies can use it. Distance counts spatial transitions to the approach cell, ignoring turn and toggle costs. Neighbor order is forward, right, left and reverse relative to current heading. Both modes continue mapping and planning after each observation. The commitment is an exploration priority, not a fixed sequence of moves.

## Protocol

For each environment we used 40 pilot, 480 training, 180 tuning and 500 final seeds. The four fixed levels have equal weight. See design.md for exact seed ranges, model seeds and tie rules. The design was recorded after the pilot, before final generation. Analysis code was implemented during data collection. This was an internal design record. No outcomes were used for retuning. Different reset seeds can generate similar or identical missions.

For each seed the six deterministic schedules switch at action counts 0, 8, 16, 24 or 32, or never (coded as 40). Each was executed from the same reset seed, yielding 28,800 trajectories including 12,000 final trajectories. Every schedule's actions before its switch and decision features through the switch were checked against the no-switch reference. Terminal cases have no further decisions. The fixed comparator maximizes tuning success over all six clocks. The reactive rule requires an uncrossed doorway within a threshold distance and a threshold number of actions without map growth. Selection compares 72 threshold pairs and both pure strategies. In the table's level order the tuning winners are never, distance zero with age at least eight, always door and always door.

The learned rule estimates success for each later clock minus success from switching now on the same training seed. Regress each vector jointly on unresolved training episodes using a separate ExtraTreesRegressor by level and time, 100 trees with minimum leaf size 20, all features available and squared-error splits. The fourteen inputs are discovered map size, distinct visited cells, counts of observed, crossed and closed doors, known targets, actions since discovery of a new map cell, map growth over the last four actions, visits to the present cell, frontier and door approach distances, whether the modes propose different actions, and their two integer action codes. Missing distances are −1. Switch at the first boundary where every predicted contrast is nonpositive. Otherwise wait and reassess. When the episode ends without a switch we use the never column. The learned rule was fitted on a different set of seeds from tuning, with more data. This compares specific procedures, without equalizing training sample sizes.

## Results

Rates are percentages. K is the tuned action count. The last column gives changes of solved status for learned versus tuned clock. The hindsight oracle looks at all six test outcomes on each seed.

| Environment | K | Frontier | Door | Clock | Reactive | Learned | Oracle | Rescues / losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BabyAI-GoToObjMazeS4-v0 | never | 83.8 | 78.8 | 83.8 | 83.8 | 83.0 | 93.2 | 3 / 7 |
| BabyAI-GoToObjMazeS6-v0 | 32 | 57.6 | 56.8 | 56.8 | 57.2 | 54.6 | 72.0 | 20 / 31 |
| BabyAI-GoToOpen-v0 | 0 | 59.6 | 62.0 | 62.0 | 62.0 | 58.8 | 74.4 | 24 / 40 |
| BabyAI-GoTo-v0 | 0 | 54.4 | 55.4 | 55.4 | 55.4 | 56.2 | 67.8 | 7 / 3 |
| Equal-weight mean | | 63.85 | 63.25 | 64.50 | 64.60 | 63.15 | 76.85 | 54 / 81 |

Other paired differences in points for learned minus comparator were −1.45 [−2.55, −0.30] versus reactive, −0.70 [−2.25, 0.80] versus unchanged frontier and −0.10 [−1.60, 1.40] versus immediate doorway priority. The close aggregate result for the two tuned controls reflects identical policies on three levels. On GoToObjMazeS6 the reactive rule rescues three and loses one relative to its fixed clock. The 95% percentile ranges use 10,000 paired bootstrap replicates, with 500 seeds resampled independently within each fixed level via multinomial counts of gains, losses and ties. They condition on the training and tuning samples. The declared primary contrast is learned minus tuned clock. Other contrasts are descriptive. We have no sample of independent benchmark families.

## Reproduction

In this directory, use Python 3.12 and the following commands.

~~~sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
sha256sum -c design.sha256
.venv/bin/python analyze.py
.venv/bin/python -m unittest -v test_study
.venv/bin/python verify_online.py
~~~

The four supplied npz files contain binary outcome matrices y, no-switch feature histories x, action streams a, starting offsets and counts. Regenerate them first if desired with these commands.

~~~sh
.venv/bin/python collect.py 1000 40 pilot.npz
.venv/bin/python collect.py 5000 480 train.npz
.venv/bin/python collect.py 10000 180 tune.npz
.venv/bin/python collect.py 50000 500 test.npz
~~~

The final direct execution check fits the same worker controllers from training cases, acts in all 2,000 held-out environments and compares each action sequence, switching time and final outcome with its recorded evaluation. The script consults the evaluation record only after each episode ends. Another check regenerates all six clocks for 12 held-out seeds. The data files store action and feature padding with −1. The decision CSV gives schedule labels in actions, including 40 for no switch, and terminal outcomes in the six columns prefixed y.

Sources: M. Chevalier-Boisvert et al. [BabyAI](https://arxiv.org/abs/1810.08272), 2018. M. Chevalier-Boisvert et al. MiniGrid & MiniWorld, NeurIPS 36, 2023. [Official documentation](https://minigrid.farama.org/environments/babyai/).

## Release audit and limits

The installed minigrid 3.0.0 source confirms that all four environment IDs use the same GoTo class. This is a single procedural navigation family with four configurations, each containing a 3 by 3 room maze. Their native episode limits are 144, 324, 576 and 576 primitive actions, computed as room size squared times nine rooms and one navigation instruction. The 40-action deadline is tighter on larger rooms. Each of the six choices sees the same deadline and primitive action costs. The hand-written search itself is outside that budget.

The class places 1, 1, 18 or 18 movable objects including the one used to generate the mission. Objects need not have unique descriptions. With BABYAI_DONE_ACTIONS unset, the verifier rewards facing any adjacent object matching the mission after an action. For this study the native success reward, 1 − 0.9 × step count / native limit, is reduced to a binary indicator. Partial observations have occlusion, a known compass and a hand-parsed instruction. Learned decisions can exploit level identity via separate fits. Success under this intervention does not test language acquisition, benchmark transfer, wall-clock efficiency, or behavior at the native deadlines.

Source locations in the installed distribution:

- minigrid/__init__.py registers the level IDs and overrides.
- minigrid/envs/babyai/goto.py defines GoTo defaults and mission generation.
- minigrid/core/roomgrid.py sets the view size, blocks vision through walls and connects rooms with unlocked doors.
- minigrid/minigrid_env.py implements action dynamics, image construction and the positive success reward.
- minigrid/envs/babyai/core/roomgrid_level.py establishes deadlines and applies the native verifier.
- minigrid/envs/babyai/core/verifier.py implements GoToInstr and the optional done-action setting.

For the subsequent fresh study described in ../confirmation.md, use the unchanged worker and collector. The three archives use fresh offsets and do not overwrite the first study. Run these in the same environment as above.

~~~sh
unset BABYAI_DONE_ACTIONS
.venv/bin/python collect.py 15000 2400 fresh_fit.npz
.venv/bin/python collect.py 20000 900 fresh_tune.npz
.venv/bin/python collect.py 60000 2000 fresh_test.npz
.venv/bin/python -m unittest -v test_fresh
~~~

The additional seed tests check all 26,000 disjoint reset seeds across the seven archives, including the pilot and five fresh fitting and validation partitions. They verify decision prefixes across actions and replay the first and last seed of each fresh level and split against the installed environment. Regenerating all six trajectories for those 24 cases checks 144 simulations. New reset seeds need not imply unique layouts.
