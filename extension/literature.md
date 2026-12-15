# Reading notes for *A Score Is Not a Policy*

These notes connect the [October 2026 manuscript](https://arxiv.org/abs/2609.00874v2) to the four references recorded in the project's research notes. The section, equation and table numbers refer to the linked primary texts. Experimental suggestions below are adaptations. They do not imply that the corresponding experiments have been run.

## The four references from the project discussion

### What would the system do by default?

**Stuart Russell and Eric Wefald (1991). [Principles of Metareasoning](https://doi.org/10.1016/0004-3702%2891%2990015-C). Artificial Intelligence 49, 361–395.** [Author copy, PostScript](https://people.eecs.berkeley.edu/~russell/papers/aij-principles.ps).

Section 4.1, equations 2–4, measures the net value of a computation against the external action the system would otherwise take. A partial computation can change which further computations are worth doing. Its value therefore depends on how deliberation continues. Section 5.3.2 spells out the single-step assumption.

In Scout both branches continue computing. The closest contrast is the opportunity cost of spending a scarce replacement now. With one replacement remaining, persisting retains the option to replace later. A branch that persists until the end answers a different question from a branch that defers to pass 5. The default and the residual budget belong in the definition of advantage. Equal numbers of worker passes control one component of cost. A supervisor that takes longer to run can still lower net utility.

### How far must the evaluation look ahead?

**Nicholas Hay, Stuart Russell, David Tolpin and Solomon Eyal Shimony (2012). [Selecting Computations: Theory and Applications](https://arxiv.org/abs/1207.5879v1). UAI.**

Theorem 4 expresses value under a continuation policy as expected terminal decision quality less accumulated computation cost. Definition 6 specifies a myopic policy that can stop or buy one more observation. Further observations can matter jointly even if one observation rarely changes the preferred action.

The distinction explains why predicting an immediate loss delta and predicting a useful replacement can yield different rankings. A strong test would clone all causal state at a common pass, compare eligible actions to the horizon, then deploy the resulting controller from the start. A cloned-state comparison alone averages over the state distribution that generated the clones. The deployed controller can change this distribution. Hay et al. model observations about alternatives. Replacing a latent commitment changes the worker's trajectory itself. Their sampling bounds do not transfer directly.

### What makes a fixed control competitive?

**Kohei Honda, Ryo Yonetani, Mai Nishimura and Tadashi Kozuno (2024 version). [When to Replan? An Adaptive Replanning Strategy for Autonomous Navigation using Deep Reinforcement Learning](https://arxiv.org/abs/2304.12046v3).**

Section V.E and Table I compare a learned replanner with distance-based, stuck-based, time-based and time-with-patience rules. In the Dijkstra/DWA configuration the stuck rule performs well on easy layouts with few replans. Periodic strategies become more competitive as obstacles increase, at a higher replanning count. A strong baseline depends on the planner, map and metric.

Compare a validation-selected clock, an observable progress rule, and a learned controller on the same worker. Report intervention counts and successes by task condition. A stop rule based on true errors uses unavailable labels. An implementable analogue could use prediction disagreement between successive passes. Selecting a clock after seeing test outcomes gives a descriptive comparator. Selecting it on development cases tests a procedure a user could deploy.

### What does a learned continuation policy actually observe?

**Weichen Xu, Zhenhua Liu, Lin Luo, Yaobo Liang, Chengtang Yao, Qingyu Mei, Jian Cao, Xixin Cao, Xing Zhang, Jiaolong Yang and Baining Guo (2026). [Continue or Replan? Bernoulli-Continuation Policy Learning for Adaptive Horizon Execution](https://arxiv.org/abs/2608.03483v1).**

Sections 3.1–3.3 and Figure 2 describe a frozen vision-language-action model and a trainable execution-horizon head. Equations 3–4 factor an ordered choice into probabilities of surviving earlier horizons and stopping at the chosen horizon. The head computes the logits together from the predicted chunk and context. The factorization itself provides no new observation between candidate horizons. Training uses GRPO with a fixed-horizon reference rollout. Equations 7–8 gate an asymmetric function of relative model calls by trajectory success. Failed trajectories receive zero even when cheap.

This suggests separating three sources of value. A clock sets one horizon for all cases. A context-conditioned head can choose at the start of a commitment. A feedback policy can use new evidence after each pass. Comparing the last two at the same action budget isolates the value of waiting for information. Offline supervised fitting on complete action tables differs from the paper's trajectory-level reinforcement learning. A direct implementation claim would require its rollout groups, objective, reference and optimization procedure.

## Complementary primary sources

- **Pierre-Luc Bacon, Jean Harb and Doina Precup (2017). [The Option-Critic Architecture](https://arxiv.org/abs/1609.05140v2). AAAI.** Theorem 2 connects a termination gradient to the advantage of the running option over choosing through the policy over options. This gives a useful sign check. If the current commitment is unusually good, terminating it should be less attractive. Scout's cached directional vector and local gradient path do not implement the option-critic estimator.
- **Alex Graves (2016). [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983v6).** ACT learns the amount of recurrent processing per input and penalizes ponder cost. Scout's fixed-pass test changes which commitment guides the remaining passes. A claim about saving inference steps would require a separate variable-budget test.
- **Andrea Banino, Jan Balaguer and Charles Blundell (2021). [PonderNet: Learning to Ponder](https://arxiv.org/abs/2107.05407v2).** Section 2 places a distribution on halting steps, trains with expected prediction loss and regularizes toward a truncated geometric prior. A hazard model over replacement passes can share the algebra while assigning a different meaning to stopping. Refinement continues after a refresh.
- **Lin Xu, Frank Hutter, Holger H. Hoos and Kevin Leyton-Brown (2008). [SATzilla: Portfolio-based Algorithm Selection for SAT](https://arxiv.org/abs/1111.2249). Journal of Artificial Intelligence Research 32, 565–606.** The introduction contrasts an ideal per-instance oracle with a learned selector. Sections 3.1 and 4.2 account for feature cost. Enumerating six schedules similarly measures what perfect selection among those six could buy. Information available only after solving the instance cannot be used to realize that bound. This earlier Xu paper addresses a different problem from the 2026 robotics study.
- **Susan Athey and Stefan Wager (2021). [Policy Learning with Observational Data](https://arxiv.org/abs/1702.02896v6). Econometrica 89, 133–161.** The object of interest is welfare attained by an assignment rule within a feasible policy class. For a complete table of action outcomes the utility of a held-out choice can be looked up directly. Missing counterfactuals in observational data motivate that paper's doubly robust estimation. Its asymptotic guarantees do not automatically apply to correlated rows from a common worker.

## A diagnostic linking these ideas

For case i, let u(i,a) denote terminal utility for action a, b the default and p(i) the policy choice. Put d(i) = u(i,p(i)) − u(i,b). With the same case weights throughout,

    mean gain = Pr[p ≠ b] × E[d | p ≠ b]
              = E[max(d,0)] − E[max(−d,0)].

When no decision changes, the mean gain is zero and the conditional gain is undefined. For binary success the two terms in the second line are rescue and loss probabilities. For token accuracy they are magnitudes, so counts alone can hide a small number of large losses. Use token-count weights for micro accuracy and uniform episode weights for an episode mean. A pooled rank statistic places no lower bound on this gain.

For a fixed finite table, the per-case maximum averaged over cases minus the largest column mean bounds any selector's gain over that column. The bound applies to those actions, cases, weights and realized outcomes. Maximizing over a single noisy rollout per action can reward favorable noise. For stochastic workers the expected maximum of sampled outcomes can exceed the maximum expected outcome. Repeated continuations and a separate evaluation sample are needed to estimate the value of a feasible policy.

## Restart precedents used in the final design

- Henry Kautz, Eric Horvitz, Y. Ruan, Carla Gomes and Bart Selman (2002). [Dynamic Restart Policies](https://www.microsoft.com/en-us/research/publication/dynamic-restart-policies/). AAAI. Predicting the future duration of randomized backtracking from progress and comparing dynamic restarts with fixed cutoffs directly precedes our question about progress-conditioned revision. The new experiment changes the fallback at a fixed deadline and prices the same early trigger against each fallback.
- Matthew Streeter (2019). [Bayes Optimal Early Stopping Policies for Black-Box Optimization](https://arxiv.org/abs/1902.08285). The optimal stopping formulation uses prefixes and expected time to success. A fixed deadline and one available restart produce a different objective and admissible policy set.
