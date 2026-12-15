# How the paid-observation study relates to prior work

The October review audit (analysis/PAPER2_REVISION_PLAN.md in hidden_stars) asks for a fixed comparator selected before testing, matched intervention budgets, terminal credit and explicit signal limitations. The project literature notes identify four papers on metareasoning and replanning. We treat those notes as a record of the discussion. Direct reviewer quotations are unavailable.

## Primary sources

1. Stuart Russell and Eric Wefald (1991), [Principles of Metareasoning](https://doi.org/10.1016/0004-3702%2891%2990015-C), Artificial Intelligence 49, 361–395. Section 4.1, equations 2–4, prices a computational action relative to the default external action and distinguishes partial from complete computations. Section 5.3.2 explains the single-step assumption. The correct alternative to reading now can be blind continuation followed by another chance to read.

2. Nicholas Hay, Stuart Russell, David Tolpin and Solomon Eyal Shimony (2012), [Selecting Computations: Theory and Applications](https://arxiv.org/abs/1207.5879v1), UAI. Theorems 4–5 express policy value as expected terminal quality less computation costs and bound the expected number of computations by perfect information value divided by price. Definition 6 formalizes the myopic approximation. Our read-count inequality specializes the same argument using the attainable value of the free history. Here each opportunity to act can expire while the worker advances.

3. Jaromír Janisch, Tomáš Pevný and Viliam Lisý (2018 manuscript), [Classification with Costly Features using Deep Reinforcement Learning](https://arxiv.org/abs/1711.07364v2), formulation of the partially observable decision process. The agent buys individual features or makes a prediction, balancing acquisition cost against classification error. Our observation opportunities arrive in order, expire, and inform a single switch whose timing changes terminal outcomes. The paired complete tables permit direct finite-sample optimization.

4. Falk Lieder and Thomas L. Griffiths (2020), [Resource-rational analysis](https://doi.org/10.1017/S0140525X1900061X), Behavioral and Brain Sciences 43, e1. The abstract motivates objectives constrained by cognitive resources. The price sweep here is a sensitivity analysis. Its units require empirical calibration before making resource claims.

5. Kohei Honda, Ryo Yonetani, Mai Nishimura and Tadashi Kozuno (2024 version), [When to Replan?](https://arxiv.org/abs/2304.12046v3), §V.E and Table I. Time, stuck and hybrid rules provide credible navigation controls. Our intervention changes one exploration priority under a fixed deadline. General navigation or repeated replanning performance is outside that comparison.

6. Weichen Xu et al. (2026), [Continue or Replan?](https://arxiv.org/abs/2608.03483v1), §§3.1–3.3. A continuation head can compute the ordered horizon logits together from context and a proposed action chunk. Such factorization alone does not require acquiring new observations between candidate horizons. This motivates giving the initial-only comparator access to all legal schedules.

7. Wassily Hoeffding (1963), [Probability inequalities for sums of bounded random variables](https://doi.org/10.1080/01621459.1963.10500830), Journal of the American Statistical Association 58, 13–30. Theorem 2 gives the bounded independent-variable tail inequality used for the price-grid certificate.

## Scope for the manuscript

The underlying Bellman principle, pricing of computations and acquisition of costly features have substantial precedent. The defensible contribution here is a controlled comparison of every initial schedule assignment with selective, expiring observation histories on the same worker trajectories. Complete paired outcomes let us compute the entire empirical price curve exactly and bound the population gap on a fixed grid without enumerating policy counts in the confidence penalty. These results specialize familiar tools to a restricted, auditable intervention. They establish no priority claim for costly observation control as a general algorithm. The study still needs a broader systematic search of active sensing and optimal stopping with costly observations before any stronger novelty claim.

Keep the training-selected initial comparator separate from the best empirical test assignment. Report gross outcomes, read counts and net value separately. A controller accessing fewer symbols may still take more time. The only claimed budget match concerns worker actions within a benchmark.
