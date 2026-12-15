"""Out-of-block replay on public Scout records. No model execution or external I/O."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "papers/beyond-the-clock/results/decision_level_metrics.csv"
OUTCOMES = ROOT / "experiments/schedule_sweep_k2/per_episode_matrix.csv"
SEED = 53017


def read_data():
    for path, digest in [(BASE, '07f3d5eb047ff8bece7c61ba7c816eaf420d7e74fd6713c6a86ddd57ed86099d'),
                         (OUTCOMES, '9599a9b57d7c1496455903945bcb2bf1dbd8f9873c53bf697f86a18e8e855e7e')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input bytes: {path}")
    return align(pd.read_csv(BASE), pd.read_csv(OUTCOMES))


def align(decisions, rows):
    if decisions.hard_intervene.any() or decisions.duplicated(["episode_id","eligible_pass"]).any():
        raise ValueError("Persist-only reference paths required with unique keys.")
    outcome = rows.pivot(index="episode_id", columns="schedule_k", values="tokens_correct")
    if (list(outcome.columns) != list(range(2,8)) or outcome.isna().any().any()
            or not rows.passes_executed.eq(8).all()
            or not rows.groupby("episode_id").tokens_valid.nunique().eq(1).all()):
        raise ValueError("Require all six clocks with matched tokens and passes.")
    ids = outcome.index
    valid = rows.groupby("episode_id").tokens_valid.first().loc[ids].to_numpy()
    y = outcome.to_numpy()
    if not ((valid > 0).all() and (y >= 0).all() and (y <= valid[:,None]).all()):
        raise ValueError("Invalid token counts.")
    keys = pd.MultiIndex.from_product([ids, range(2,8)])
    z = decisions.set_index(["episode_id","eligible_pass"]).loc[keys]
    x = z[["c","d","rho","q","alpha","beta"]].to_numpy().reshape(-1,6,6)
    if not np.isfinite(x).all() or not (z.dwell_over_m.to_numpy().reshape(-1,6) == np.arange(1,7)/8).all():
        raise ValueError("Invalid reference observations.")
    return np.array([int(s.split(':')[1]) for s in ids]), x, y, valid


def partitions(ids, gap=110):
    # The complete archive has IDs 0..4606, including rows with no clock endpoints.
    for block in np.array_split(np.arange(4607),8):
        test = (ids >= block[0]) & (ids <= block[-1])
        train = (ids < block[0]-gap) | (ids > block[-1]+gap)
        yield train, test


def features(x, t, kind):
    if kind == "score":
        return x[:,t,5:]
    if kind == "history":
        return x[:,:t+1,:5].reshape(len(x),-1)
    return x[:,t,:5]


def fit(x, y, kind):
    models = []
    for t in range(5):
        # Fit contrasts in token counts for the pooled micro endpoint.
        future_advantage = y[:,t+1:] - y[:,t,None]
        if kind == "trees":
            model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=32,
                                        random_state=SEED+t, n_jobs=1)
            if future_advantage.shape[1] == 1:
                future_advantage = future_advantage[:,0]
        else:
            model = make_pipeline(StandardScaler(), Ridge(alpha=100.))
        models.append(model.fit(features(x,t,kind), future_advantage))
    return models


def select(x, models, kind):
    # Choices indexed 0..5, denoting passes 2..7. Stop observing upon replacement.
    choice = np.full(len(x), 5)
    for t, model in enumerate(models):
        active = np.flatnonzero(choice == 5)
        if not len(active):
            break
        predictions = model.predict(features(x[active],t,kind)).reshape(len(active),-1)
        if not np.isfinite(predictions).all():
            raise ValueError("Invalid prediction.")
        choice[active[predictions.max(axis=1) <= 0]] = t
    return choice


def replay(ids, x, y):
    folds = np.full(len(ids), -1)
    kinds = ["score","state","history","trees"]
    policies = {name: np.full(len(ids),-1) for name in ["clock",*kinds]}
    for f,(tr,te) in enumerate(partitions(ids)):
        folds[te] = f
        policies['clock'][te] = y[tr].sum(axis=0).argmax()
        for kind in kinds:
            policies[kind][te] = select(x[te], fit(x[tr], y[tr], kind), kind)
    if any((c < 0).any() for c in policies.values()):
        raise ValueError("Incomplete fold coverage.")
    # Constrain the original calibrated trigger to exactly one optional replacement.
    trigger = x[:,:,5].astype(np.float32) > np.float32(.4982)
    trigger[:,-1] = True
    policies["trigger"] = trigger.argmax(axis=1)
    policies["oracle"] = y.argmax(axis=1)
    return folds, policies


def intervals(ids, data, width, reps=10000):
    # Non-overlapping ID blocks as sensitivity checks. Predictions held fixed.
    groups, ind = np.unique(ids//width,return_inverse=True)
    aggregate = np.zeros((len(groups),data.shape[1]))
    np.add.at(aggregate,ind,data)
    rng = np.random.default_rng(SEED)
    results = []
    for offset in range(0,reps,100):
        sample = aggregate[rng.integers(len(groups),size=(min(100,reps-offset),len(groups)))].sum(axis=1)
        results.append(100*sample[:,:-1]/sample[:,[-1]])
    return np.percentile(np.vstack(results),[2.5,97.5],axis=0).T


def marginal_return(y, actions, folds):
    """Expected total correct after uniformly permuting actions within each fold."""
    total = 0.
    for f in np.unique(folds):
        mask = folds == f
        total += y[mask].mean(axis=0) @ np.bincount(actions[mask],minlength=y.shape[1])
    return float(total)


def main():
    ids, x, y, valid = read_data()
    folds, policies = replay(ids,x,y)
    correct = np.column_stack([y[np.arange(len(y)),p] for p in policies.values()])
    diff = correct - correct[:,[0]]
    report = {"episodes":len(ids), "valid_tokens":int(valid.sum()),
              "length_runs":int(1+np.count_nonzero(np.diff(valid))),
              "fold_clock":[int(policies['clock'][folds==f][0]+2) for f in range(8)]}
    intervals_by_size = {str(width): intervals(ids,np.column_stack([diff,valid]),width)
                         for width in [1,33,110,220]}
    for j,(name,action) in enumerate(policies.items()):
        d = diff[:,j]
        shuffled = marginal_return(y,action,folds)
        by_block = np.bincount(ids//110,weights=d)
        report[name] = dict(
            shuffled_gain_pp=float(100*(shuffled-correct[:,0].sum())/valid.sum()),
            matched_assignment_pp=float(100*(correct[:,j].sum()-shuffled)/valid.sum()),
            net_tokens_by_id110=by_block.astype(int).tolist(),
            counts_k2_to_k7=np.bincount(action,minlength=6).tolist(),
            micro_pct=float(100*correct[:,j].sum()/valid.sum()),
            macro_pct=float(100*(correct[:,j]/valid).mean()),
            gain_pp=float(100*d.sum()/valid.sum()),
            gain_by_fold_pp=[float(100*d[folds==f].sum()/valid[folds==f].sum()) for f in range(8)],
            by_width_95pp={k:v[j].tolist() for k,v in intervals_by_size.items()},
            changed=int((action!=policies["clock"]).sum()), wins=int((d>0).sum()),
            losses=int((d<0).sum()), gross_correct=int(d[d>0].sum()), gross_lost=int(-d[d<0].sum()))
    report['fixed'] = [{"k":k+2, "micro_pct":float(100*u.sum()/valid.sum()),
                       "macro_pct":float(100*(u/valid).mean())} for k,u in enumerate(y.T)]
    pd.DataFrame({"episode_id":[f"all:{i:08d}" for i in ids],"fold":folds,
                  **{k:v+2 for k,v in policies.items()}}).to_csv(HERE/"choices.csv",index=False)
    (HERE/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(pd.DataFrame([dict(policy=k,**report[k]) for k in policies]).drop(
        columns=['net_tokens_by_id110','gain_by_fold_pp','by_width_95pp']).to_string(index=False))


if __name__ == "__main__":
    main()
