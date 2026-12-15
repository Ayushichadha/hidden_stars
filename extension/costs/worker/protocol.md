# Cost of executing one cap-set search

We know the earlier utility and query outcomes. This timing study uses the same 8,192 test starts as a paired workload. It provides no new independent evidence of solution quality. Fix four policies before timing. Use the training-selected initial map, repeated threshold, and the published policies at 0.01 and 0.03. For each, execute one path from the seed through terminal independent verification. Include permutation generation, construction, decisions, and worker comparisons. Exclude loading the policy, shared task table setup, disk I/O, and comparison to the archive.

Cross all four policies with two implementations of score access.

* **Direct** returns a bit computed from the incumbent size.
* **Checked** independently verifies the incumbent on each paid read and uses the verified size to return the bit. The initial signal remains direct for everyone. This is a sensitivity test of requiring a fresh certificate check at each subsequent release, including repeated incumbents. It deliberately forgoes caching.

Reuse the original independent integer verifier and worker. Keep a terminal check in both settings. Warm up on 32 disjoint starts across all eight combinations. Shuffle the test starts and shuffle all eight combinations within each start (Random seed 825104). Pin the single-threaded process to one logical CPU. Retain all timings. Match every output against the archived construction at the selected clock. Check every path against the archived choices and signals. Log outcomes and calls with process CPU and elapsed nanoseconds. Store time before the terminal check as well as through completion.

Primary resource contrast is the difference of mean process CPU milliseconds per completed start, policy at 0.01 minus repeated threshold, separately in the two modes. Report descriptive paired 95% bootstrap intervals by resampling contiguous blocks of 64 starts in execution order, 10,000 draws with NumPy seed 825105. Show all policies and both clocks (process and elapsed). Report mean counts of construction calls, reads and independent checks separately. These intervals describe variation within one machine run. Hardware, system load, verifier and implementation choices can change the result. Do not convert the original prices into seconds.
