# ALFWorld · how much can tie breaking matter?

A retrospective replay of the original ALFWorld text games finds a one-win empirical opportunity from later observations under a 12-command deadline. This is smaller than the seven-win spread among initial rules tied for best performance on the fitting games.

We kept the original scene split of 97 fitting games, 43 tuning games and 134 games on four unseen layouts. The tuning games serve as an additional diagnostic. There was no new tuning. A worker searches likely object locations. Switching changes how it prioritizes categories of locations for the rest of the episode. Choices are after 0, 2, 4, 6, 8 commands or never. The initial reading is free. Each later reading reveals whether any pickup has occurred and whether the two location queues disagree about the next location. The worker still uses its own feedback. Earlier success ends the need to acquire information.

We fit every policy for success within 12 commands and applied the same choices under all three evaluation deadlines. The selective policy considered the same seven hypothetical observation prices as BabyAI, from zero to 0.05 in success units. Immediate switching won ties. Each fitted rule, including the rule required to read while still deciding, switched immediately for both initial signals. All used zero additional observations. At 12 commands they solved 94/97 fitting games and 42/43 tuning games. Across the four unseen layouts the counts were 68/77, 10/11, 26/27 and 18/19.

| Command budget | Deployed wins | Best fixed | Best initial assignment | Best live history at zero price | Hindsight |
|---|---:|---:|---:|---:|---:|
| 12 | 122 | 126 | 128 | 129 | 130 |
| 20 | 130 | 132 | 134 | 134 | 134 |
| 50 | 134 | 134 | 134 | 134 | 134 |

All rows cover the same 134 games. Only the deployed column uses plans learned on fitting games. The other columns optimize retrospectively for each deadline. At 12 commands the optimal histories add one success at a minimum of 64 paid readings across this sample, for an empirical break-even price of 1/64. Both development splits have zero break-even price. By command 20, the best initial assignment already attains the hindsight ceiling.

At the start, pickup is always false. The remaining bit permits 36 initial assignments. Twenty attain the best fitting count of 94. Replaying those twenty gives 121 to 128 wins on unseen games. The first four fixed schedules also tie for best on fitting games and produce 122, 122, 124 and 126 test wins. An earlier analysis favored never switching on ties among tuning clocks. The different convention here is inherited from the adjacent selective observation solver. This sensitivity and four-layout sample limit inferences about policy quality. No population interval is reported.

## Reproduction

Inputs are copies of seen.npz and unseen.npz from the earlier benchmarks/alf experiment using [ALFWorld](https://alfworld.github.io/) text games from json_2.1.3_tw-pddl.zip. Only the archived arrays are required. The replay uses Python 3.12 and NumPy 2.3.5 with the adjacent baby and theory directories. Run in this directory.

~~~sh
sha256sum -c inputs.sha256
python -B replay.py
python -B -m unittest -v test_household
~~~

The replay rewrites results.json and traces.csv. Clock indices 0–5 correspond to the ordered choices above, terminal command 51 marks failure by command 50, and a four-bit mask indicates paid readings from earliest to latest in increasing bit order. Selective rule suffixes encode prices in units of 0.0001. Within each rule net12 lists success rate less price times mean reads at every listed price, for sensitivity to repricing a fixed policy. The fitted trees and tie audit are in results.json.
