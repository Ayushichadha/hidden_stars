# ASTRA III · does explicit feedback change what agents try?

[Protocol](protocol.md) · [Assignment](design.json) · [Session records](sessions/) · [Selected programs](results.csv) · [Controls](references.csv) · [Estimates](summary.json)

The earlier [four-session experiment](../../metareasoning/spencer/protocol.md) changed both interaction count and feedback. Here 40 fresh Codex contexts each made four submissions, one at a time. ASTRA denotes the experimenter role. We used the same underlying service without control over its snapshot, randomness or inference settings. Neither an API key nor new model calls are needed for replay.

The experiment used ten random permutations of the actions and ten disjoint sets of matrices. Each block included one session in every cell. The model saw a list of move definitions in every condition. Disclosing the dictionary also told it which program letter would execute each move. With feedback it saw the average discrepancy and number of minimizers on 64 starts after each trial. With masking it saw only the acceptance count. Each knew its condition. The selector always saw the true development scores. Every block used 256 new test starts shared by all selected programs. Across blocks this gives 2,560 distinct test starts. The primary contrast has **20 session pairs** across ten blocks.

| Dictionary | Feedback | Mean test score | Tried pure W | Mean W moves across 32 | Session elapsed (s) | Evaluator CPU (ms) | Visible tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Disclosed | Visible | 1.1359 | 10/10 | 24.1 | 18.06 | 1,076 | 346.1 |
| Disclosed | Masked | 1.1283 | 10/10 | 21.7 | 17.23 | 1,003 | 283.4 |
| Opaque | Visible | 1.0940 | 7/10 | 12.2 | 18.46 | 869 | 342.9 |
| Opaque | Masked | 1.0584 | 1/10 | 6.9 | 20.66 | 774 | 279.8 |

**The data leave the average gain unresolved.** Explicit feedback increased the mean selected score by 0.02162, with 95% block bootstrap range [−0.01013, 0.05065] and two-sided paired randomization p = 0.176. The visible session won 10 pairs, tied 5 and lost 5. The disclosed gain was 0.00766 and the opaque gain 0.03558. Their difference was −0.02792 [−0.07930, 0.02520]. These latter estimates are descriptive. Effect sizes are in units of discrepancy divided by √10. The exact test flips the two session labels independently within each matched pair, conditional on dictionary and block, using integer score sums. It requires no interference across overlapping sessions. The percentile ranges resample ten entire blocks and may be unstable at this sample size.

Every disclosed session opened with eight W moves. Directly executing W scored **1.13941**, above all four group means. A sweep of pure A through D scored 1.07641 and four random distinct programs scored 0.96919. These controls use one list per block, with the random control using seed 5117 plus block index. The W label happened to be D five times, E three times and A twice. The sweep omitted it three times. The opaque contrast is vulnerable to label preferences. Session feedback includes advance notice and longer replies. Latency could leak information even with numbers masked. The shared filesystem relied on instruction following for isolation.

## What was metered

* The 160 proposals consumed 10,240 worker runs and 92,160 scored matrices, with no early stopping. Rollout process CPU summed to 37.224 seconds and elapsed time within that same code to 15.165 seconds. The live commands start a new Python process each time and process CPU aggregates threads. Neither the live thread count nor scheduling was controlled. Shared loads and numerical library startup can affect measurements.
* Mean live evaluator CPU rose by 84.1 ms [15.4, 153.8] per feedback session. As a separate sensitivity check, [replay_cpu.py](replay_cpu.py) interleaves four replays of the frozen lists in a single warmed, pinned, single-thread process. Mean CPU was 228.0 vs 196.3 ms, a difference of 31.7 ms [18.7, 45.0]. The change in proposed operations matters even with equal evaluation counts. Replays measure worker costs only.
* Session elapsed covers instructions ready through the final trial, including model decisions, tool invocation and scheduling. The mean difference was −0.68 s [−2.03, 1.10]. These overlapping durations cannot be added to obtain study wall time.
* The 12,522 reference tokens cover only the displayed task, programs and interface replies. Each string was separately encoded without its trailing newline under o200k_base. Visible sessions averaged 62.9 extra tokens. No system messages, hidden reasoning, dispatch text, shell wrappers, replayed context or final acknowledgments are counted. Provider token usage, accelerator time, energy and billing are unavailable.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 in this directory. The [dispatch template](dispatch.txt) uses a workspace-specific path. Substitute S01 through S40 for fresh contexts, each launched with no prior conversation and in increasing ID order, allowing overlap. Use a fresh ASTRA_LOGS directory for new sessions. All 40 original sessions supplied four valid programs. Only submissions were logged. A fresh model run can differ.

~~~sh
python -m unittest -v test_live
python analysis.py --replay
python replay_cpu.py
~~~

The first command checks assignment, masking, the selector, primary estimate and all 2^20 label flips independently. The second verifies hashes, reruns the 160 proposals and comparison programs, reconstructs the test scores and checks every distinct retained terminal matrix on all 1,024 signings. Identical programs within a block share a deterministic result. The third summarizes the stored timing control. To retime use an available logical core.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python replay_cpu.py --collect-core 3 /tmp/new-astra-timings.json
~~~

Optional visible-text recount with Node and the bundled vocabulary follows.

~~~sh
npm install --prefix /tmp/astra-tokenizer --ignore-scripts js-tiktoken@1.0.21
NODE_PATH=/tmp/astra-tokenizer/node_modules python analysis.py --tokenize
~~~
