"""Recompute the cap-set point estimates in Table 4 with Python's standard library."""

import gzip
import json
from collections import defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "metareasoning"
CONFIRMATION = ROOT / "confirmation"
PRICES = ("0.01", "0.03")


def decide(tree, signals):
    """Follow a stored policy using only the symbols it buys after time zero."""
    history = signals[0]
    reads = 0
    for t in range(len(signals)):
        if t:
            action = tree[history]
            if action == "stop":
                return t, reads
            if action == "wait":
                history += "-"
                continue
            if action != "buy":
                raise ValueError(f"Unknown policy action {action!r}")
            reads += 1
            history += signals[t]
        if tree[history + "!"] == "stop":
            return t, reads
    return len(signals), reads


def rows():
    expected = 96_200_000
    for part in range(32):
        with gzip.open(CONFIRMATION / f"rows{part:02d}.json.gz", "rt") as stream:
            for row in json.load(stream):
                if row["seed"] != expected:
                    raise ValueError(f"Missing or out-of-order start {expected}")
                expected += 1
                yield row


def check(label, actual, expected):
    if not isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{label} differs from stored result ({actual} vs {expected})")


def main():
    policies = json.loads((ROOT / "cap/policies.json").read_text())
    published = json.loads((CONFIRMATION / "results.json").read_text())
    groups = defaultdict(lambda: [0] * 6)
    scores = dict.fromkeys(PRICES, 0)
    requests = dict.fromkeys(PRICES, 0)
    threshold_score = threshold_reads = n = 0
    for row in rows():
        n += 1
        sizes = [state[1] for state in row["prefix"]]
        signals = "".join("1" if size >= 37 else "0" for size in sizes)
        rewards = list(map(len, row["solutions"]))
        if len(rewards) != 6 or len(signals) != 5:
            raise ValueError("Expected five decision times and six terminal sets")
        for clock, score in enumerate(rewards):
            groups[sizes[0]][clock] += score
        stop = signals.find("1")
        stop = 5 if stop < 0 else stop
        threshold_score += rewards[stop]
        threshold_reads += min(stop, 4)
        for price in PRICES:
            action, count = decide(policies[price], signals)
            scores[price] += rewards[action]
            requests[price] += count

    # Each initial cardinality may choose a different best clock in hindsight.
    check("sample size", n, 32_768)
    initial = sum(max(group) for group in groups.values()) / n
    check("initial policy", initial, published["initial"])
    check("threshold score", threshold_score / n, published["threshold_gross"])
    check("threshold reads", threshold_reads / n, published["threshold_queries"])
    print(f"{n:,} paired starts, {6 ** len(groups):,} initial assignments")
    print(f"Best assignment by exact initial size: {initial:.6f} vertices")
    print("Price    Reads    Gross       Net         vs initial    vs repeated")
    for price in PRICES:
        c = float(price)
        reads = requests[price] / n
        gross = scores[price] / n
        net = gross - c * reads
        repeated = (threshold_score - c * threshold_reads) / n
        gains = [net - initial, net - repeated]
        for name, value in (("reads", reads), ("gross", gross), ("net", net)):
            check(name, value, published[price]["queries" if name == "reads" else name])
        for j, gain in enumerate(gains):
            check(f"gain {j}", gain, published[price]["gains"][j])
        print(f"{c:.2f}    {reads:.4f}   {gross:.6f}   {net:.6f}   "
              f"{gains[0]:+.6f}     {gains[1]:+.6f}")
    print("All point estimates match. See confirmation/confirm.py for bootstrap limits.")


if __name__ == "__main__":
    main()
