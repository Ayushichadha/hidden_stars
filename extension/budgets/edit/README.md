# Should the next edit start from the best or the most recent program?

[Protocol](protocol.md) · [Search](study.py) · [Archive](logs.jsonl) · [Held-out scores](heldout.csv) · [Paired analysis](summary.json)

We compared three proposal rules under three assignment protocols across 192 campaigns. The 1,728 searches used 82,944 program evaluations in development. Each initial pair of proposals is shared within a campaign. The editor always replaces exactly two letters. A duplicate triggers another draw. Memory is the earlier list and its scores. The logged parent is a zero-based index or null for an independent draw.

| Proposal rule | Common cases | Fresh cases | Confirmation only | Confirmation pooled |
|---|---:|---:|---:|---:|
| Edit best | 1.11190 | 1.10909 | 1.11183 | 1.11154 |
| Edit latest | 1.11007 | 1.10834 | 1.10966 | 1.11020 |
| Uniform list | 1.11145 | 1.10964 | 1.11134 | 1.11224 |

Each number is the deployed mean radius sum over 128 new layouts per campaign. The last two columns summarize the same search with two different readouts. Both planned intervals cross zero. With common cases the advantage of copying the best over copying the latest was 0.00182 [−0.00012, 0.00377]. For the incumbent editor, pooled confirmation changed the mean by −0.00036 [−0.00230, 0.00161] from spending all trials in a common batch. This experiment cannot establish equivalence.

Run the offline replay from this directory with Python 3.12 and NumPy 2.3.5.

~~~sh
python -m unittest -v test_edit
python report.py
~~~

To generate a new run, copy this directory alongside the live worker into a scratch tree, omitting logs.jsonl and heldout.csv. Set numerical threads to one and choose an available CPU. The original run used logical core 3.

~~~sh
taskset -c 3 python study.py search
sha256sum logs.jsonl > sealed.sha256
taskset -c 3 python study.py test
python report.py
~~~
