# Autonomous Research Under Computational Budgets

[Paper](paper/budgets.pdf) · [LaTeX](paper/budgets.tex) · [Live session viewer](live/explore.html) · [Full verification](verify.sh)

A research agent has a finite number of trials. Should it compare new ideas on the same cases or evaluate each on fresh ones? The earlier study asked when to intervene within a run. Here we vary what an experimenter learns across runs and measure the quality of its final recommendation. All results concern restricted programs and offline benchmarks.

## Adaptive case reuse

[New matched study](reuse/) · [5,632 recommendations](reuse/outcomes.csv) · [Recorded decisions](reuse/data/) · [Live study planning calculations](reuse/diagnostics.json)

A race that decides whether to reuse cases from estimated covariance performed worse than always pairing in 512 fresh blocks. The estimated difference in normalized improvement was −0.00428 with a 95% paired interval of −0.00712 to −0.00184. The eight fixed schedules and two uniform designs use the same candidate menu as the adaptive race. The power calculations use earlier live session records.

## Follow a campaign

From the directory containing budgets/ and autoresearch/, run the following with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. In the repository, this directory is extension/.

~~~sh
python budgets/allocation/replay.py --index 0
python budgets/allocation/replay.py --index 0 --arm independent
python budgets/allocation/replay.py --index 0 --new-seed 730000000
bash budgets/verify.sh
~~~

The first two commands reconstruct every choice in one archived search. The third executes a fresh campaign. The final command checks hashes, candidate choices, calculations and the manuscript tables. It takes several minutes on one core. The simulator is optional for these checks. See [navigation](transfer/) for full simulator regeneration. No model API or network access is required for the offline checks.

## What the experiments found

| Study | Controlled comparison | Main finding |
|---|---|---|
| [Eight mathematical objectives](allocation/) | 384 blocks, 4,608 searches, 147,456 development calls | Pairing increased the race's held-out gain by 0.02883 in normalized units. Independent starts produced the larger best individual gain. |
| [BabyAI navigation](transfer/) | 384 searches, 27,648 training episodes, 1,280 new missions | Pairing reduced variance by 68.1%. The mean effect on success was −0.033 percentage points with a 95% range of −0.850 to +0.752. |
| [Live ASTRA experiments](live/) | 24 randomized pairs, 288 submitted programs, 6,144 test layouts | The observed difference of +0.00187 in radius sum was uncertain. The two-sided randomization test gave p = 0.312. |
| [Automatic editing](edit/) | 1,728 searches, 82,944 development evaluations, 24,576 test layouts | Neither retaining the best parent nor reserving a confirmation batch showed a clear benefit in the planned comparisons. |

These four studies have separate protocols, endpoints and sampling units. The live experiment is distinct from the 40-context study of feedback visibility in the first paper. ASTRA denotes Codex contexts serving as experimenters. Per-trial CPU and elapsed times exclude model-side billing and accelerator usage.

## Inspect the evidence

- [All mathematical choices](allocation/campaigns.jsonl.gz), [mean effects](allocation/contrasts.csv) and [1,820-menu sensitivity analysis](allocation/menus.json)
- [BabyAI search decisions](transfer/raw/searches.csv), [mission outcomes](transfer/raw/holdout.jsonl.gz) and [estimates](transfer/raw/summary.json)
- [Every program submitted by the live agents](live/sessions/), [final scores](live/results.csv) and [test statistics](live/summary.json)
- [Automatic edit history](edit/logs.jsonl) and [held-out construction scores](edit/heldout.csv)

For the paper, run latexmk -pdf -halt-on-error budgets.tex in paper/. Rebuild the data-driven exhibits there with python figures.py and python tables.py. For the mathematical figure run python figure.py . in allocation/. The scripts use Matplotlib 3.10.8. See [bibliography notes](paper/refs.md) for related work. The repository records local protocols and file digests. It has no external registration.
