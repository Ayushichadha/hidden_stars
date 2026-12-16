# Research priorities for the two studies

The [extended manuscript](preprint/score-policy.pdf) is a technical record. The two research questions merit separate submissions. The first asks whether a later reading changes a worker decision enough to pay for it. The second asks which experiments select a better program for future use. Their primary sampling units differ.

## A Score Is Not a Policy

**1. Test naturally changing evidence.** The [neural follow-up](metareasoning/inspection/) now isolates the effect of choosing when to inspect. The frozen policy clears every fixed calendar under the stated simulation model. The gain is small, drops sharply when noise increases, and disappears on optical digits. The cap-set bit cannot support this comparison because it only rises.

* Next, define an observed signal from a navigation or reasoning worker with multiple failure modes. Use task-native evidence and an actual service deadline.
* Keep commitment, sensing and treatment options identical across policies. Benchmark against single inspection, every fixed calendar, repeated checking, and a richer continuous initial signal. Include an exact or analytic worker when available.
* Fix signal bins, timing rules, cost model and the smallest worthwhile difference on development families. Keep the next task family untouched. Test a confidence policy with calibration learned without full counterfactual labels. Quantify what recalibration costs.

**2. Rebuild the neural evidence.** Recover the exact preprocessing, original puzzle IDs and weights if possible. Otherwise document a fresh dataset and split by source puzzle before augmentation. Establish a worker with measurable full-grid success. Train independent checkpoints and save complete forced schedules plus predictions and costs. Select baselines on development families and reserve untouched families for the primary comparison. Report exact solves alongside pooled token accuracy, changes, rescues and losses. Quantify dependence across families and seeds. The historical one-checkpoint replay cannot supply this test.

**3. Link charges to service budgets.** Compare cached state, recomputed verification and paid model inference separately. Record wall deadlines, overruns, process CPU, accelerator time, request and response tokens, cache hits and billed amounts where available. Freeze a cost model from development traces and report the Pareto frontier of quality against measured time. The current 0.025 price is a reward preference. A worker already tracking its cardinality may have almost no marginal measurement cost.

**4. Extend the theory only with new trajectories.** For two interventions log every legal continuation after the first branch, including signals on that new path. Validate on a small enumerable problem. Reusing a no-intervention prefix after changing the worker would bias the estimate.

## Autonomous Research Under Computational Budgets

**1. Stabilize the decision to change designs.** The [matched-menu follow-up](budgets/reuse/) found a loss of 0.00428 relative to always pairing. Negative covariance estimates from the few shared cases did not persist on any of the 90 diagnostic comparisons. Test a prior fitted on other tasks, a minimum-evidence rule and shrinkage toward sharing. Retain the always-paired race, paired uniform allocation and an archive-only recommendation. Count the cost of creating new cases separately from running programs. Freeze the menu and protocol before drawing further campaigns.

**2. Increase independent agent replication.** The [40 sessions](costs/) estimate the effect of numerical feedback. The [48 sessions](budgets/live/) estimate the effect of shared cases. Their exact two-sided p-values are 0.176 and 0.312. Do not pool them. Choose a practical effect in advance and use the variance of paired session differences to plan new independent blocks. For a rough two-sided 5% test with 80% power, use 7.85 times the squared ratio of paired standard deviation to target difference, then check power by simulation under the planned stratification. More starts for one proposal cannot replace additional sessions. The [planning calculation](budgets/reuse/diagnostics.json) suggests about 276 sessions for a circle radius difference of 0.002 or 220 for a sign-matrix difference of 0.02. These hypothetical effects and estimated variances need validation before committing to a run.

**3. Test generalization and leakage.** Run fresh blocks on multiple task families and model snapshots. Isolate sessions at the filesystem level, restrict access to the evaluation service and log only permitted inputs, proposed programs, public decisions and measured costs. Retain failures and invalid outputs. Compare the same submitted lists under independent reranking to distinguish proposal quality from selection quality.

## Before public submission

* Obtain a human review of author attribution, citations, permissions, novelty and overlap with prior preprints. Reconcile any remaining numerical differences across historical drafts. Cite overlapping work explicitly.
* Freeze protocols and held-out sets with an independently timestamped record. Archive runnable environments, data provenance, code revisions and any external dependencies. Have someone reproduce the primary numbers from a clean checkout.
* For ICML, check the official requirements at submission time. Prepare a focused anonymous manuscript and supplement, remove identifying links and metadata, and review the applicable disclosure and concurrent-submission rules. Keep the signed preprint and the review package separate.
* No record claim follows from the mathematical screen. A future record attempt would require a full problem-specific verifier, a current comparison and a separately checked construction.
