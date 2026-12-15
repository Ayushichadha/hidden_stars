# BabyAI selective sensing

Use Python 3.12 and NumPy 2.3.5 from this directory. Frozen copies of the earlier fresh_fit and fresh_test trajectories and of the worker and collector are in inputs/. All policy fitting, scoring, tests and confidence intervals run offline.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c design.sha256
python -B sensing.py
python -B ceiling.py
python -B -m unittest -v test_sensing
~~~

The first pass overwrites summary tables, plans and traces in place. Bootstrap draws are fixed. The gzip timestamps may vary. Each JSON file gives a separate entry per price. The columns of table and by_level are success, mean additional observations and net utility. The levels appear in the same order as in inputs/collect.py and policies in the order of RULES in sensing.py. Each contrast subtracts the named control's net utility from the selective rule. In the traces, switch 40 means no switch. A future committed time can fall after success. The four low mask bits correspond to optional readings at actions 8, 16, 24 and 32. Each paid reading reveals both features. In plans.json the top-level lists hold levels, integer keys are prices times 10,000, read nodes contain branches and a fallback, and commit indices multiply by eight to get action counts.

To optionally check the new trajectories against the simulator, install inputs/requirements.txt in a fresh environment and run the following.

~~~sh
unset BABYAI_DONE_ACTIONS
python -B validate_fresh.py
~~~

To regenerate data in a separate working copy use the commands below. They overwrite their outputs. Each archive contains binary schedule outcomes y, primitive action sequences a and the reference worker's observations x at decision boundaries. Padding is −1. The collector verifies equality of actions and features through the common prefix of each schedule with the reference.

~~~sh
unset BABYAI_DONE_ACTIONS
python -B inputs/collect.py 75000 800 heldout.npz
python -B inputs/collect.py 15000 2400 inputs/fresh_fit.npz
python -B inputs/collect.py 60000 2000 inputs/fresh_test.npz
~~~
