"""Feature-based arms: handcrafted features + LightGBM / random forest / logistic regression / support vector machine.

Early stopping and (optional) Optuna search use the PTB-XL validation fold only.
Saved scores are on the logit scale (same format as the other arms).

Usage:
  python train_classic.py --model lgbm --seed 0 [--task common|superdiag|all]
  python train_classic.py --model rf --seed 0
  python train_classic.py --model svm --seed 0                            (deterministic; one seed is enough)
  python train_classic.py --model lgbm --feature_set mrmr_40 --seed 0     (from feature_selection.py)
  python train_classic.py --model lgbm --optuna 30 --seed 0               (equal search budget)
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from data import PROCESSED, PTBXL_SPLITS, RESULTS, eval_sets, ptbxl_splits


def feature_table(source):
    return pd.read_parquet(PROCESSED / f"{source}_features.parquet").set_index("record")


def feature_matrices(feature_set=None, task="common"):
    """{split: (F, y)} including the training split, and the feature names."""
    b = ptbxl_splits(task)
    splits = {"train": b["train"], **eval_sets(task)}
    tables, out = {}, {}
    for name, (_, meta, y) in splits.items():
        k = "ptbxl" if name in PTBXL_SPLITS else name
        if k not in tables:
            tables[k] = feature_table(k)
        out[name] = (tables[k].loc[meta["record"].values], y)
    names = list(out["train"][0].columns)
    if feature_set:
        names = json.loads((PROCESSED / "feature_sets.json").read_text())[feature_set]
    return {k: (F[names].to_numpy(np.float32), y) for k, (F, y) in out.items()}, names


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Scaler:
    """Median imputation + percentile clipping + z-score (fitted on the training split only)."""

    def fit(self, F):
        self.med = np.nanmedian(F, 0)
        G = np.where(np.isnan(F), self.med, F)
        self.lo, self.hi = np.percentile(G, [0.5, 99.5], 0)
        G = np.clip(G, self.lo, self.hi)
        self.mu, self.sd = G.mean(0), G.std(0) + 1e-6
        return self

    def transform(self, F):
        G = np.clip(np.where(np.isnan(F), self.med, F), self.lo, self.hi)
        return ((G - self.mu) / self.sd).astype(np.float32)


def train_lgbm(D, seed, workers, p=None, keep=None):
    """keep: a list that receives the fitted booster of every class (None for a class without a model)."""
    p = p or {}
    params = dict(objective="binary", learning_rate=p.get("lr", 0.05), num_leaves=p.get("num_leaves", 31),
                  min_child_samples=p.get("min_child", 20), feature_fraction=p.get("ff", 0.7),
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=p.get("l2", 1.0),
                  seed=seed, num_threads=workers, verbose=-1)
    Ftr, ytr = D["train"]
    Fva, yva = D["val"]
    z = {k: np.zeros((len(F), ytr.shape[1]), np.float32) for k, (F, _) in D.items() if k != "train"}
    for j in range(ytr.shape[1]):
        if ytr[:, j].sum() < 5 or yva[:, j].sum() < 1:
            for k in z:
                z[k][:, j] = logit(ytr[:, j].mean())
            if keep is not None:
                keep.append(None)
            continue
        m = lgb.train(params, lgb.Dataset(Ftr, ytr[:, j]), num_boost_round=2000,
                      valid_sets=[lgb.Dataset(Fva, yva[:, j])], callbacks=[lgb.early_stopping(100, verbose=False)])
        if keep is not None:
            keep.append(m)
        for k in z:
            z[k][:, j] = m.predict(D[k][0], raw_score=True, num_iteration=m.best_iteration)
    return z


def train_rf(D, seed, workers, p=None):
    p = p or {}
    Ftr, ytr = D["train"]
    m = RandomForestClassifier(n_estimators=p.get("n", 500), min_samples_leaf=p.get("leaf", 3),
                               max_features=p.get("mf", "sqrt"), n_jobs=workers, random_state=seed)
    m.fit(np.nan_to_num(Ftr, nan=-999), ytr)
    z = {}
    for k, (F, _) in D.items():
        if k == "train":
            continue
        pr = m.predict_proba(np.nan_to_num(F, nan=-999))
        z[k] = np.stack([logit(pj[:, 1] if pj.shape[1] == 2 else np.zeros(len(F))) for pj in pr], 1)
    return z


def train_logistic(D, seed, workers, p=None):
    p = p or {}
    Ftr, ytr = D["train"]
    sc = Scaler().fit(Ftr)
    z = {k: np.zeros((len(F), ytr.shape[1]), np.float32) for k, (F, _) in D.items() if k != "train"}
    for j in range(ytr.shape[1]):
        if ytr[:, j].sum() < 5:
            for k in z:
                z[k][:, j] = logit(ytr[:, j].mean())
            continue
        m = LogisticRegression(C=p.get("C", 0.1), max_iter=2000).fit(sc.transform(Ftr), ytr[:, j])
        for k in z:
            z[k][:, j] = m.decision_function(sc.transform(D[k][0]))
    return z


def train_svm(D, seed, workers, p=None):
    """Support vector machine with a radial basis kernel, one per class. The decision value is saved as score;
    it is mapped to a probability by the Platt scaling of evaluate.py, as for every other arm."""
    p = p or {}
    Ftr, ytr = D["train"]
    sc = Scaler().fit(Ftr)
    Xtr = sc.transform(Ftr)
    X = {k: sc.transform(F) for k, (F, _) in D.items() if k != "train"}
    z = {k: np.zeros((len(F), ytr.shape[1]), np.float32) for k, F in X.items()}
    for j in range(ytr.shape[1]):
        if ytr[:, j].sum() < 5:
            for k in z:
                z[k][:, j] = logit(ytr[:, j].mean())
            continue
        m = SVC(C=p.get("C", 1.0), kernel="rbf", gamma="scale", class_weight="balanced", cache_size=1000)
        m.fit(Xtr, ytr[:, j])
        for k in z:
            z[k][:, j] = m.decision_function(X[k])
        print(f"class {j}: {len(m.support_)} support vectors", flush=True)
    return z


MODELS = {"lgbm": train_lgbm, "rf": train_rf, "logistic": train_logistic, "svm": train_svm}


def optuna_search(model, D, seed, workers, n):
    import optuna

    from train_resnet import macro_auc

    def objective(t):
        if model == "lgbm":
            p = dict(lr=t.suggest_float("lr", 0.01, 0.2, log=True), num_leaves=t.suggest_int("num_leaves", 8, 128, log=True),
                     min_child=t.suggest_int("min_child", 5, 100, log=True), ff=t.suggest_float("ff", 0.3, 1.0),
                     l2=t.suggest_float("l2", 1e-3, 10, log=True))
        elif model == "rf":
            p = dict(n=300, leaf=t.suggest_int("leaf", 1, 20, log=True), mf=t.suggest_float("mf", 0.05, 0.6))
        else:
            p = dict(C=t.suggest_float("C", 1e-3, 10, log=True))
        z = MODELS[model]({"train": D["train"], "val": D["val"]}, seed, workers, p)
        return macro_auc(D["val"][1], z["val"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    s.optimize(objective, n_trials=n)
    print(f"Optuna best validation AUROC {s.best_value:.4f}: {s.best_params}", flush=True)
    return s.best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="lgbm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--feature_set", default=None)
    ap.add_argument("--optuna", type=int, default=0)
    ap.add_argument("--task", default="common", choices=["common", "superdiag", "all"])
    a = ap.parse_args()
    name = (a.model + (f"_{a.feature_set}" if a.feature_set else "") + (f"_opt{a.optuna}" if a.optuna else "")
            + ("" if a.task == "common" else f"_{a.task}"))
    out = RESULTS / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    D, names = feature_matrices(a.feature_set, a.task)
    print(f"{name}: {len(names)} features, {len(D['train'][1])} training records", flush=True)
    p = optuna_search(a.model, D, a.seed, a.workers, a.optuna) if a.optuna else None
    if p:
        (out / "params.json").write_text(json.dumps(p, indent=1))
    for split, z in MODELS[a.model](D, a.seed, a.workers, p).items():
        np.save(out / f"{split}_logit.npy", z)
    print(f"{name} seed{a.seed} done", flush=True)


if __name__ == "__main__":
    main()
