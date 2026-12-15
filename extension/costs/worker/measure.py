"""Run the archived cap-set policies online, one search at a time."""
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
CAP = ROOT.parents[1] / "metareasoning" / "cap"
sys.path.insert(0, str(CAP))
from run_math import WIDTH, refill, tables, verify  # noqa: E402
sys.path.pop(0)

SEED = 825104
MODES = ("direct", "checked")
POLICIES = ("initial", "threshold", "0.01", "0.03")
FIELDS = ("block", "order", "seed", "mode", "policy", "clock", "history",
          "size", "reads", "constructions", "checks", "search_cpu_ns",
          "search_wall_ns", "cpu_ns", "wall_ns")
INPUTS = [ROOT / "measure.py", ROOT / "protocol.md"] + [
    CAP / p for p in ("run_math.py", "policies.json", "results.json",
                      "test.json.gz", "decisions.json.gz")]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    params = json.loads((CAP / "policies.json").read_text())
    params["initial"] = json.loads((CAP / "results.json").read_text())[
        "initial_control"]["training_map"]
    return tables("cap5"), params


def execute(seed, mode, name, tab, params):
    """No precomputed paths, bits or results are available to the controller."""
    start_wall = time.perf_counter_ns()
    start_cpu = time.process_time_ns()
    rng = random.Random(seed)
    ids = list(range(len(tab[0])))
    orders = [rng.sample(ids, len(ids)) for _ in range(1 + 5 * WIDTH)]
    best = refill("cap5", tab, orders[0])
    constructions, reads, checks = 1, 0, 0
    h = str(int(len(best) >= 37))
    tree = params.get(name)
    clock = 5
    for t in range(5):
        if clock == 5:
            if name == "initial":
                switch = t == tree[int(h[0])]
            else:
                action = "wait"
                if t > 0:
                    action = "buy" if name == "threshold" else tree[h]
                    if action == "buy":
                        reads += 1
                        if mode == "checked":
                            size = verify("cap5", best)
                            checks += 1
                        else:
                            size = len(best)
                        h += str(int(size >= 37))
                    elif action == "wait":
                        h += "-"
                if name == "threshold":
                    switch = h[-1] == "1"
                elif t == 0 or action == "buy":
                    switch = tree[h + "!"] == "stop"
                else:
                    switch = action == "stop"
            if switch:
                clock = t
        for j in range(WIDTH):
            order = orders[1 + t * WIDTH + j]
            keep = ()
            if t >= clock:
                support = set(best)
                keep = [v for v in order if v in support][4:]
            candidate = refill("cap5", tab, order, keep)
            constructions += 1
            if len(candidate) > len(best):
                best = candidate
    search_cpu = time.process_time_ns() - start_cpu
    search_wall = time.perf_counter_ns() - start_wall
    size = verify("cap5", best)
    checks += 1
    cpu = time.process_time_ns() - start_cpu
    wall = time.perf_counter_ns() - start_wall
    return best, (clock, h, size, reads, constructions, checks, search_cpu,
                  search_wall, cpu, wall)


def design(seeds):
    rng = random.Random(SEED)
    seeds = list(seeds)
    rng.shuffle(seeds)
    for block, seed in enumerate(seeds):
        cells = [(m, n) for m in MODES for n in POLICIES]
        rng.shuffle(cells)
        for order, (mode, name) in enumerate(cells):
            yield block, order, seed, mode, name


def inputs():
    with gzip.open(CAP / "test.json.gz", "rt") as f:
        rows = {r["seed"]: r for r in json.load(f)}
    with gzip.open(CAP / "decisions.json.gz", "rt") as f:
        paths = json.load(f)
    if list(rows) != paths["seeds"] or list(rows) != list(range(82000000, 82008192)):
        raise ValueError("unexpected seed set")
    return rows, paths


def expected(row, paths, params, name):
    i = row["seed"] - 82000000
    bits = "".join(str(int(p[1] >= 37)) for p in row["prefix"])
    if name == "initial":
        return params[name][int(bits[0])], bits[0], 0
    if name == "threshold":
        t = paths["threshold"][i]
        return t, bits[:t + 1], min(t, 4)
    p = paths[name]
    return p["clock"][i], p["history"][i], p["queries"][i]


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use taskset -c <one available CPU> python measure.py")
    tab, params = setup()
    rows, paths = inputs()
    meta = dict(python=platform.python_version(), platform=platform.platform(),
                affinity=sorted(os.sched_getaffinity(0)), starts=len(rows),
                warmup=32, seed=SEED, inputs={p.name: digest(p) for p in INPUTS},
                clocks={c: vars(time.get_clock_info(c))
                        for c in ("process_time", "perf_counter")})
    model = next((line for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), "")
    meta["cpu_model"] = model.partition(":")[2].strip()
    manifest = ROOT / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    for _, _, seed, mode, name in design(range(82520000, 82520032)):
        execute(seed, mode, name, tab, params)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for block, order, seed, mode, name in design(rows):
        best, result = execute(seed, mode, name, tab, params)
        t, h, q = expected(rows[seed], paths, params, name)
        if (result[0], result[1], result[3]) != (t, h, q):
            raise ValueError(("path mismatch", seed, name))
        if sorted(best) != rows[seed]["solutions"][t]:
            raise ValueError(("solution mismatch", seed, name))
        writer.writerow((block, order, seed, mode, name, *result))
        if order == 7 and (block + 1) % 1024 == 0:
            print(block + 1, "matched starts checked", flush=True)
    raw = ROOT / "paths.csv.gz"
    raw.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    meta["raw_sha256"] = digest(raw)
    manifest.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
