# ASTRA writes optimization programs

[Design](protocol.md) · [Session interface](lab.py) · [Submission records](sessions/) · [Complete results](results.csv) · [Intervals](summary.json)

In each of 24 blocks, two fresh agent contexts designed six programs each for the 12-circle worker. Both received the same initial batch of eight starts. One reused it and the other received fresh batches for every subsequent trial. The live intervention includes disclosure of the sampling rule. The test set had 256 fresh cases per block. The replication unit is a session pair. ASTRA names the experimenter role. The model is shared and its snapshot, sampling and accelerator costs are unavailable.

The common-case winner scored 1.13729 compared with 1.13542 for fresh cases. The estimated difference of +0.00187 had a stratified bootstrap range of [−0.00155, 0.00484] and a two-sided sign-flip p-value of 0.312. There were 14 wins, 7 losses and 3 ties. All sessions completed. Across 288 submissions, there were 61 unique programs. A fixed list of six programs achieved 1.13684 on common cases. Evidence for a general benefit of pairing in this live design is limited.

Read the first 48 lines of data in results.csv for the agent sessions. The remaining 96 rows evaluate a fixed sweep and a random list on both designs. The columns common and fresh give scores when the same frozen list is independently reranked. The test column gives the original winner. The list_best column uses evaluation data and is optimistic. CPU in milliseconds covers each program's worker evaluation and aggregation. Session seconds run from the ready prompt to the last evaluation and include tool delays and scheduling. Neither covers provider-side billing. Blank timing cells are automated reference rows.

The dispatch template shows the exact initial instruction for R01. We substituted session identifiers in ascending order, with multiple agents active at the same time. The agents shared a filesystem and relied on instructions restricting file access. The interface displays the history of programs and mean gains, allowing a reader to reconstruct each response with the memory function.

~~~sh
python -m unittest -v test_live
python analyze.py /tmp/replayed-circle-results
~~~

The second command repeats the entire numerical experiment from stored submissions. To run new contexts, use a new copy of lab.py in an empty directory, change the path in dispatch.txt, and substitute IDs R01 through R48. New choices and timing can differ. The public hashes are local consistency checks. They do not supply an external timestamp.
