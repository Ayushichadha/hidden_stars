"""Descriptive comparisons on the existing revisit sample. No extra fitting on test data."""
import csv
import json
from pathlib import Path
import numpy as np
from revisit import initial
from routing import choose

def compare(row, rules):
    i = row["id"]
    u = np.load(f"data/revisit_{i}.npz")["u"]
    train, test = u[:256], u[256:]
    sign = -1 if i == 19 else 1
    idx = np.arange(len(test))
    old = choose(sign * test[:, 0], rules[i-1]["rule"])
    threshold, plans = initial(train)
    new = plans[(test[:, 0] > threshold).astype(int)]
    values = sign * test[idx, 3+new]
    assert np.isclose(values.mean(), row["real_split"], atol=1e-12, rtol=0)
    return dict(id=i, sense="min" if sign < 0 else "max",
                prior_rule_AA_or_BB=sign*test[idx, 3+3*old].mean(),
                always_AB=sign*test[:, 4].mean(), live_binary=row["live"],
                initial_real=values.mean(), threshold_signed=threshold,
                low_plan=("AA","AB","BA","BB")[plans[0]],
                high_plan=("AA","AB","BA","BB")[plans[1]],
                gain_over_live=sign*(values.mean()-row["live"]))

if __name__ == "__main__":
    rules = json.loads(Path("routing.json").read_text())
    rows = [compare(row, rules) for row in json.loads(Path("revisit.json").read_text())]
    with open("diagnostic.csv","w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
