# ALFWorld text-game replay

Run commands from this directory with the supplied `../prefix.py`. All 140 official `valid_seen` games provide scene-disjoint fitting (97) and tuning (43). Evaluation covers all 134 `valid_unseen` games on four layouts. The worker uses location frequencies from 3,553 training walkthroughs. See `design.md` for policy selection and `secondary.md` for the exploratory information bound.

## Offline checks

With Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0, run

```sh
python -m unittest -v test_alf
```

Four checks cover the supplied arrays, outcomes and per-game choices, decision prompt and order mappings, and a fresh fit and replay in a temporary directory. No simulator, model access or download is needed. To regenerate `choices.csv`, `results.json` and `secondary.json` in place run `python analyze_alf.py` and then `python secondary.py`.

The NPZ files contain scene IDs, task types, 25 observed features at each of five decision times (all −1 after success), and commands to solve for each fixed switch. In the CSV, 0, 2, 4, 6 and 8 are commands before switching, 50 denotes no switch, and a step count of 51 denotes failure by 50. Agent and repeat columns map the returned IDs in batches 1–2 and 3–4 to the same game order. Each pair scores 128/134 wins by 12 commands, agreeing on 129 decisions. The four layouts limit generalization. The repeated order is a sensitivity check on the same games.

## Regenerate observations from the simulator

Use a working copy. These commands overwrite generated files. Linux needs Git, curl, a C/C++ toolchain, Make and CMake. The official [ALFWorld data](https://github.com/alfworld/alfworld/releases/tag/0.4.2) and simulator are separate downloads.

```sh
python3.12 -m venv /tmp/alfenv
. /tmp/alfenv/bin/activate
python -m pip install numpy==2.3.5 scikit-learn==1.8.0 termcolor==3.4.0 tqdm==4.70.1 \
  'textworld[pddl]==1.8.0' fast-downward-textworld==20.6.4 \
  'git+https://github.com/alfworld/alfworld.git@aaba6870f86c5be6a08a491f32a50b906227bc3e'
curl -fL https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip -o /tmp/alf.zip
export PYTHONHASHSEED=0 ALFWORLD_DATA=/tmp/alfa
sha256sum -c design.sha256
python collect.py /tmp/alf.zip valid_seen /tmp/seen.jsonl
python collect.py /tmp/alf.zip valid_unseen /tmp/unseen.jsonl
python analyze_alf.py /tmp/seen.jsonl /tmp/unseen.jsonl
python secondary.py
python verify.py /tmp/alf.zip 3
python cards.py /tmp/alf.zip /tmp/unseen.jsonl
manifest="$PWD/cards.sha256"
(cd /tmp && sha256sum -c "$manifest")
python -m unittest -v test_alf
```

Collection checks the archive digest and shared action prefixes. Verification independently executes the fitted tree policy in TextWorld on all 134 evaluation games without the collection cache. Card generation writes four `/tmp/house*.txt` files. The digests check the exact inputs for the experimental language-agent batches described in `agent_protocol.md` and `prompt.txt`. Scoring reuses the recorded answers. Generating fresh responses is a separate experiment.
