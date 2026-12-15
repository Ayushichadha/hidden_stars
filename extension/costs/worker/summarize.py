"""Verify timing records and estimate paired mean differences from one host."""
import csv
import gzip
from itertools import zip_longest
import json
import numpy as np

from measure import (CAP, FIELDS, INPUTS, MODES, POLICIES, ROOT, design, digest,
                     expected, inputs, setup)

TIMES = ("cpu_ns", "wall_ns", "search_cpu_ns", "search_wall_ns")
NUMS = ("clock", "size", "reads", "constructions", "checks") + TIMES


def checked_rows():
    rows, paths = inputs()
    _, params = setup()
    raw = ROOT / "paths.csv.gz"
    meta = json.loads((ROOT / "manifest.json").read_text())
    if digest(raw) != meta["raw_sha256"] or meta["inputs"] != {
            p.name: digest(p) for p in INPUTS}:
        raise ValueError("input or log hash mismatch")
    with gzip.open(raw, "rt") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError("unexpected fields")
        for row, assignment in zip_longest(reader, design(rows)):
            if not row or not assignment:
                raise ValueError("wrong log length")
            if tuple(row[k] for k in FIELDS[:5]) != tuple(map(str, assignment)):
                raise ValueError("order or assignment mismatch")
            _, _, seed, mode, name = assignment
            t, h, q = expected(rows[seed], paths, params, name)
            size = len(rows[seed]["solutions"][t])
            counts = (t, size, q, 21, 1 + (mode == "checked") * q)
            if row["history"] != h or tuple(int(row[k]) for k in NUMS[:5]) != counts:
                raise ValueError("decision, output or count mismatch")
            cpu, wall, search_cpu, search_wall = (int(row[k]) for k in TIMES)
            if not (0 < search_cpu <= cpu and 0 < search_wall <= wall):
                raise ValueError("invalid timing")
            yield row


def summarize():
    data = {(m, n): [] for m in MODES for n in POLICIES}
    for r in checked_rows():
        data[r["mode"], r["policy"]].append([int(r[k]) for k in NUMS])
    arr = {k: dict(zip(NUMS, np.array(v).T)) for k, v in data.items()}
    archive = json.loads((CAP / "results.json").read_text())
    targets = {"initial": (archive["initial_control"]["value"], 0),
               "threshold": (archive["threshold_mean"], archive["threshold_queries"])}
    targets.update({str(r["cost"]): (r["mean"], r["queries"]) for r in archive["curve"]})
    n = archive["n"]
    rng = np.random.default_rng(825105)
    boot = rng.integers(0, n // 64, size=(10000, n // 64))

    def difference(d):
        blocks = d.reshape(-1, 64).mean(axis=1) / 1e6
        interval = np.quantile(blocks[boot].mean(axis=1), [.025, .975])
        return dict(mean_ms=float(blocks.mean()), ci95_ms=interval.tolist())

    out = dict(starts=n, paths=sum(map(len, data.values())), modes={})
    out["totals"] = {k: sum(int(a[k].sum()) for a in arr.values())
                     for k in ("constructions", "reads", "checks", "cpu_ns", "wall_ns")}
    for m in MODES:
        stats = {}
        ref = arr[m, "threshold"]
        for name in POLICIES:
            a = arr[m, name]
            if (a["size"].mean(), a["reads"].mean()) != targets[name]:
                raise ValueError("archived mean disagreement")
            stats[name] = dict(
                mean={k: float(v.mean()) for k, v in a.items() if k not in TIMES},
                mean_ms={k[:-3]: float(a[k].mean() / 1e6) for k in TIMES},
                clock_counts=np.bincount(a["clock"], minlength=6).tolist(),
                vs_threshold={k[:-3]: difference(a[k] - ref[k]) for k in TIMES})
        out["modes"][m] = stats
    # Exploratory interaction, using the same execution blocks as above.
    out["interaction"] = {
        k[:-3]: difference(
            (arr["checked", "0.01"][k] - arr["checked", "threshold"][k])
            - (arr["direct", "0.01"][k] - arr["direct", "threshold"][k]))
        for k in TIMES}
    return out


if __name__ == "__main__":
    out = summarize()
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for mode, cells in out["modes"].items():
        for name, stats in cells.items():
            print(mode, name, stats["mean"], stats["mean_ms"], stats["vs_threshold"]["cpu"])
    print("interaction", out["interaction"])
