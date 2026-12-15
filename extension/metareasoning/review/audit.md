# Independent methods audit · 15 December 2026

I inspected the algorithms, protocols, session transcripts and stored results in this study. I verified the listed local SHA-256 manifests available during inspection and independently recalculated the exact-cardinality controls and agent comparisons below from saved rows. No additional research samples entered the audit. The Spencer pilot was still being scored, so this review covers its design and development logs only.

## What the strongest comparison establishes

The cap-set result supports a narrow positive claim. On these starts a policy fitted at a stated release price of 0.01 vertices per read beat all 36 assignments from the initial bit to a switch time, after charging the policy for every later reading. The adjusted simultaneous lower limit applies to that family of assignments. The simpler repeatedly checked threshold still had a slightly higher mean net return. Neither the saved readings nor their hypothetical price establishes a reduction in time, tokens or total optimization calls.

To test whether discarding information in the free initial bit explains the cap result, I gave an initial-only comparator the exact initial cardinality, optimizing its assignment retrospectively on the test set. For each cardinality, sum terminal rewards for each of the six clocks and take the largest column sum. Add those maxima across cardinalities, then divide by the number of starts.

| Worker | Best initial bit | Best exact initial cardinality | Paid policy net | Net minus exact |
|---|---:|---:|---:|---:|
| Cap sets | 37.310547 | 37.312378 | 37.349323 | +0.036945 |
| Cycle product, target fit | 28.628540 | 28.630737 | 28.634695 | +0.003958 |

Both rows use 8,192 fresh starts with seven observed initial sizes each. On cap sets, the 6,914 starts below size 37 account for all the improvement over the best bit assignment. The 1,278 other starts tied it. This is a **post hoc diagnostic**. The original simultaneous limits do not extend to the exact-cardinality comparison. An assignment using the initial set itself might be stronger still.

To reproduce the exact-cardinality column from this study's root, run

~~~sh
python - <<'PY'
import gzip, json, numpy as np
for task in ('cap', 'transfer'):
    with gzip.open(task + '/test.json.gz') as f:
        rows = json.load(f)
    z = np.array([r['prefix'][0][1] for r in rows])
    y = np.array([[len(s) for s in r['solutions']] for r in rows])
    print(task, sum(y[z == u].sum(0).max() for u in np.unique(z)) / len(z))
PY
~~~

## Claims requiring particular care

**Live decisions.** In the cap-set pilot, C1 and D1 each bought 851 observations, one for every low-start trajectory. They then committed to the same repair time for all observed bins. I checked equality of every seed, clock and gross return against B1, which had committed at initialization. The three gross means are 37.216797. Net return falls from 37.216797 to 37.208486 with the reads. This is direct evidence of unused observations in those sessions.

**History and advice.** In each D, E and F session, every order for a later reading came from a low-bin group. At any fixed task and time within each such session the preceding queried history is identical across current cards. The observed histories therefore give no within-round comparison of two different pasts at the same current score. The C sessions can also remember earlier aggregate displays. A causal conclusion about the value of memory would require a different design. Both F sessions followed every displayed recommendation, 48 of 48 cards in total. Agreement demonstrates adoption of the fitted policy. The agents receive the answer from the solver.

**Model replication.** The independent research unit is a conversation, with two sessions per condition. A cohort of 1,024 starts supplies terminal outcomes for a single sequence of group decisions. Repeated conditions reuse matched starts and development results. No agent-population uncertainty estimate should treat these starts or cards as independent model calls. Shared storage, instruction-based separation, uncontrolled inference effort and incomplete generation metadata restrict interpretation. In the Spencer pilot all four sessions began with eight W moves. The investigator supplied W, including access to all minimizing witnesses. Compare against pure W when interpreting any gains over the older restart/local worker.

**BabyAI.** The zero primary difference at 0.005 is mechanical. The exact empirical training cutoff already lies below this price. Both rules therefore commit at initialization. This result does not show that later information can never help. Always-read and free-selective can choose different schedules on ties. The archive is a reanalysis, and the fresh episodes use the same four level generators with a custom deadline.

**Packing.** The result against shuffled midpoint information holds the number of charged reads constant. The comparison with the fitted real-score threshold changes what the agent knows initially. It leaves open whether adding midpoint feedback to that stronger representation helps. Preparation levels share states and noise within a start. Analysis correctly clusters these repeated measurements and treats each of the 32 replication means as one unit.

**Inference.** The arithmetic in the finite-price Hoeffding argument is consistent with fixed signal maps, independent evaluation starts, a bounded reward interval chosen in advance and frozen fitted rules. The actual bootstrap limits are approximate and conditional on those fits. Price cutoffs found on evaluation data are retrospective. The confidence argument does not license applying a fixed-grid bound to a test-selected cutoff, or pooling significance across all the subsequent studies. Exact empirical optimality concerns the designated finite actions and signals.

## Reuse and integrity

Cap and cycle training use prior 4,096-row cohorts with seeds beginning at 29,000,000 and 29,010,000. The new test ranges beginning at 82,000,000 and 94,600,000 are disjoint from those training rows and the separate ASTRA runs beginning at 93,500,000 and 93,510,000. BabyAI's new offset of 75,000 is distinct from the earlier offsets within each level. Disjoint seeds support fresh draws under the same generators. They do not establish distinct missions, independent task families or public preregistration. Local hashes can identify later edits but cannot authenticate when the plans were fixed.
