# Research priorities for the two studies

The [extended manuscript](preprint/score-policy.pdf) is a technical record. The two research questions merit separate submissions. The first asks whether a later reading changes a worker decision enough to pay for it. The second asks which experiments select a better program for future use. Their primary sampling units differ.

## A Score Is Not a Policy

**1. Isolate the value of choosing when to inspect.** The [joint test](metareasoning/joint/) supports checking a later bit against both initialization and repeated checking at 0.025. The one-inspection exact-size rule comes within 0.000016 net vertices per start. The monotone bit permits a fixed schedule. Further runs with the same interface cannot resolve whether a scheduler needs to adapt to several informative paths.

* Start from the exact eight-row example in Section 14.5. Build a worker with reversible evidence or several failure modes. In navigation, for example, distinguish a blocked route from a temporarily uninformative corridor. Choose features on development missions only.
* Compare the same action menu and observation alphabet under a best initial rule, one optimized reading, the best fixed inspection schedule with early commitment, repeated readings and adaptive acquisition. Give all classes the same free information. Include the best cheap continuous initial feature.
* Freeze the primary utility, charge or deadline, splits and smallest relevant gain. Use new independent seeds and a second family of workers. Report both the estimated benefit and the uncertainty when it is close to zero. Retain the restricted claim if adaptive timing fails to beat the calendar.

**2. Rebuild the neural evidence.** Recover the exact preprocessing, original puzzle IDs and weights if possible. Otherwise document a fresh dataset and split by source puzzle before augmentation. Establish a worker with measurable full-grid success. Train independent checkpoints and save complete forced schedules plus predictions and costs. Select baselines on development families and reserve untouched families for the primary comparison. Report exact solves alongside pooled token accuracy, changes, rescues and losses. Quantify dependence across families and seeds. The historical one-checkpoint replay cannot supply this test.

**3. Link charges to service budgets.** Compare cached state, recomputed verification and paid model inference separately. Record wall deadlines, overruns, process CPU, accelerator time, request and response tokens, cache hits and billed amounts where available. Freeze a cost model from development traces and report the Pareto frontier of quality against measured time. The current 0.025 price is a reward preference. A worker already tracking its cardinality may have almost no marginal measurement cost.

**4. Extend the theory only with new trajectories.** For two interventions log every legal continuation after the first branch, including signals on that new path. Validate on a small enumerable problem. Reusing a no-intervention prefix after changing the worker would bias the estimate.

## Autonomous Research Under Computational Budgets

**1. Hold the candidate set fixed.** Cross shared and fresh evaluation cases with the same candidates, trial budget and initialization. Include uniform allocation, the existing race, a strong small menu and a rule deciding whether to reuse a case based on uncertainty among current leaders. Charge for preparation, repeats and confirmation. Score the exported program on independent cases. Keep the best individual trial as a secondary outcome.

**2. Increase independent agent replication.** The [40 sessions](costs/) estimate the effect of numerical feedback. The [48 sessions](budgets/live/) estimate the effect of shared cases. Their exact two-sided p-values are 0.176 and 0.312. Do not pool them. Choose a practical effect in advance and use the variance of paired session differences to plan new independent blocks. For a rough two-sided 5% test with 80% power, use 7.85 times the squared ratio of paired standard deviation to target difference, then check power by simulation under the planned stratification. More starts for one proposal cannot replace additional sessions.

**3. Test generalization and leakage.** Run fresh blocks on multiple task families and model snapshots. Isolate sessions at the filesystem level, restrict access to the evaluation service and log only permitted inputs, proposed programs, public decisions and measured costs. Retain failures and invalid outputs. Compare the same submitted lists under independent reranking to distinguish proposal quality from selection quality.

## Before public submission

* Obtain a human review of author attribution, citations, permissions, novelty and overlap with prior preprints. Reconcile any remaining numerical differences across historical drafts. Cite overlapping work explicitly.
* Freeze protocols and held-out sets with an independently timestamped record. Archive runnable environments, data provenance, code revisions and any external dependencies. Have someone reproduce the primary numbers from a clean checkout.
* For ICML, check the official requirements at submission time. Prepare a focused anonymous manuscript and supplement, remove identifying links and metadata, and review the applicable disclosure and concurrent-submission rules. Keep the signed preprint and the review package separate.
* No record claim follows from the mathematical screen. A future record attempt would require a full problem-specific verifier, a current comparison and a separately checked construction.
