# What is a later observation worth?

## One switch and a priced signal

At boundaries $t=0,\ldots,T-1$ a worker can switch once. Column $T$ is the legal fallback. Each start supplies terminal returns $Y_0,\ldots,Y_T$ and finite signals $Z_0,\ldots,Z_{T-1}$ from the unswitched path. Read $Z_0$ for free. At each later active boundary the supervisor can choose the current clock, defer blindly, or pay $c\ge0$ to read the current symbol and then act or defer. Skipped symbols expire. Committing to a later clock is equivalent to waiting blindly and then switching. Early termination is free to observe and absorbing, with equal outcomes in all remaining columns. The supervisor recalls purchased symbols and their times.

Measurements must leave the worker, random tape and available worker budget unchanged. All clocks must have identical worker prefixes until switching. Such a table lets us evaluate any admissible policy by lookup, charging only reads it made. Prices measure supervisor access in reward units. Actual time or token savings require separate measurement.

For policy $\pi$ let $Q_\pi$ count paid reads and $R_\pi(c)=Y_{\tau_\pi}-cQ_\pi$. Let $I$ maximize expected return over maps from the free signal to any clock, and $P(c)$ maximize expected net return over all legal policies. Stratum labels, if used, are always free. Define $G(c)=P(c)-I$. Hats denote optima on the empirical distribution. A fitted policy can trail the best clock on new samples even though $G(c)\ge0$.

## Exact recursion

Let $S$ contain rows with the same revealed history including skips. At time $T$ use $V_T(S)=\sum_{i\in S}Y_{iT}$. At earlier times remove newly absorbed rows and add their final rewards as a common offset. On the remaining active rows define

$$
D_t(S)=\max\left\{\sum_{i\in S}Y_{it},\ V_{t+1}(S)\right\},\qquad
V_t(S)=\max\left\{D_t(S),\ -c|S|+\sum_z D_t(S_z)\right\}
$$

where $S_z=\{i\in S: Z_{it}=z\}$. At time zero use only the partition term with zero charge. Divide the root total by $n$. A query is worthwhile when the partition increases total achievable continuation value by more than $c|S|$. The continuation values include subsequent chances to buy information.

**Proof.** Every deterministic decision before seeing the current symbol must be common to all active members of $S$. Blind deferral leaves them grouped. Purchasing splits them into independently controllable groups. The post-purchase maximization excludes a second purchase at the same time. Every maximizer is attainable by the corresponding contingent decisions. This proves equality by backward induction. Randomization mixes the available values and cannot improve their maximum. Deployment requires a separate fallback for unseen histories.

A row can participate in up to $2^{T-1}$ revealed subsequences. Grouping rows in time linear in node size gives $O(n2^T)$ total work for scalar price and fixed alphabet. The unpriced full-prefix calculation is simpler.

## An exact price curve

For fixed data and policy write $q=\sum_i Q_{\pi i}$ and $r=\sum_i Y_{i,\tau_i}$. The unnormalized optimum is the upper envelope of lines $r-cq$. Pointwise maximization merges candidate sets. Addition of independent child values requires only a simultaneous sweep of their breakpoints. A purchase increments each resulting $q$ by the active group size. Between consecutive breakpoints each child remains linear, so the sweep is exact. With integer rewards all crossings are rational. There are at most $1+n(T-1)$ supported lines at the root because $q$ is an integer in that range and only the highest intercept matters per slope. Intermediate subproblems still require computation.

Thus $G$ and $\widehat G$ are nonnegative, nonincreasing, convex and piecewise linear for finite alphabets and horizons. Optimal expected read counts weakly decrease with price by adding the optimality inequalities at any two prices. This property applies to optima on a common distribution. Test performance of policies optimized on another distribution need not obey it. The smallest price with no strict gain is

$$
c_\star=\max\left\{0,\ \max_{\pi:\mathbb E Q_\pi>0}
\frac{\mathbb E Y_{\tau_\pi}-I}{\mathbb E Q_\pi}\right\}.
$$

Take zero if no read is possible. This follows by asking when every line lies below the best zero-read value. A no-read policy reduces to an initial map since survival is the only later free event and absorbed rows have no remaining decision. Also $c\,\mathbb E Q_{\pi_c}\le P(0)-I$ for any net-optimal policy.

**Why multi-step evaluation matters.** Two successive independent fair bits determine by parity whether the last switch or fallback pays one. Earlier switches pay zero. Either observation alone leaves the decision equiprobable. Buying both earns $1-2c$, beating the initial value $1/2$ when $c<1/4$. A one-observation lookahead can miss the entire gain.

## Finite-sample certificate without enumerating policy counts

Let rewards lie in a prespecified interval of width $B$ and $m=T-1$ bound paid reads. Assume independent identically distributed evaluation rows or independent fixed strata with target weights equal to sample proportions. Fix the worker, signal map, acquisition model and $K$ prices before testing. At each price freeze a deployable policy $L_c$ and a legal initial-only comparator $A$ using independent development data. Define

$$
e_c=(2B+mc)\sqrt{\frac{\log(2K/\delta)}{2n}}.
$$

With probability at least $1-\delta$ simultaneously at those prices,

$$
\max\{0,\ \overline R_{L_c}(c)-\widehat I-e_c\}
\ \le\ G(c)\ \le\
\widehat P(c)-\overline Y_A+e_c .
$$

**Proof.** Fix a population-optimal initial map $A^\star$ and a population-optimal live policy $\pi^\star_c$, resolving ties independently of evaluation data. The expected contrast of $L_c$ with $A^\star$ is at most $G(c)$. Its sample contrast is at least $\overline R_{L_c}(c)-\widehat I$. The expected contrast of $\pi^\star_c$ with $A$ is at least $G(c)$, and its sample contrast is at most $\widehat P(c)-\overline Y_A$. Both paired contrasts lie in $[-B-mc,B]$. Apply one-sided Hoeffding inequalities to the two fixed contrasts conditional on training and a union bound over the $2K$ events. The lower endpoint before clipping at zero also bounds the fitted policy's gain against the best population initial map.

Between two registered prices, the chord joining upper endpoints is a valid upper bound by convexity. A lower bound is the larger of the right endpoint's lower limit and the left endpoint's lower limit minus $m$ times the price increment, since slopes lie in $[-m,0]$. Choosing breakpoints on the evaluation sample and treating them as fixed grid points is invalid. The certificate may be wide. The empirical reports use distinct, approximate bootstrap procedures.

## Reproduction

Run python -m unittest test_frontier and python frontier.py here with Python 3.12 and NumPy. Adjacent cap and baby folders provide the data and scalar DP implementations. The generic solver assumes integer rewards with sums fitting int64. Use the benchmark-specific training programs for policy traces.

| Worker | Training cutoff | Evaluation sample cutoff | Units per read |
|---|---:|---:|---|
| Cap sets | 179/3456 | 175/3457 | vertices |
| BabyAI, four levels | 1/221 | 2/137 | probability of success |

All cutoffs in frontier.json are retrospective optima. At price 0.01 the cap training optimum uses 4,373 reads on 4,096 starts. Retrospective optimization at that price on 8,192 new starts favors 12,975 reads. The training policy and retrospective optimum answer distinct questions. At price 0.005 the BabyAI training optimum makes no paid reads. See literature.md for the scope of this contribution.
