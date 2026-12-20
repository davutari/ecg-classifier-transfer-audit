"""Fast local learning: what a few labelled records of the target database buy when nothing is retrained.

Frozen: the experts, the ResNet1D embeddings and the meta-model (all fitted on PTB-XL). A random sample of n
labelled records of the target database is used in one of the following ways and the result is evaluated on the
remaining records of that database.

  none    the model as trained on PTB-XL (probabilities from the PTB-XL Platt scaling)
  platt   per-class Platt scaling refitted on the local sample
  stored  the local records are added to the episodic memory (embeddings and labels); the memory logit and the
          familiarity are recomputed and the unchanged meta-model is applied. Nothing is fitted on the local labels.
  memory  a local episodic memory: similarity-weighted labels of the k nearest local records (k = clip(n/10, 5, 20),
          weights as in the main memory), combined with the model logit by a two-input logistic model that is fitted
          on the local sample with leave-one-out retrieval
  linear  an L2 logistic head on the model logit and the standardised embedding, fitted on the local sample; the
          regularisation is chosen from C in {0.001, 0.01, 0.1} by five-fold out-of-fold log-loss
A class with fewer than --min_fit positives in the sample is left as in 'none'.

Prediction sets: label-conditional (Mondrian) quantiles at alpha = 0.1 from the out-of-fold probabilities of the
local sample (five folds), so that the calibration scores do not come from records the adaptation was fitted on.

Output: results/experiments/cls_ml/local_learning.csv (seed x split x n x repetition x method, class-macro)
Usage: python local_learning.py [--n 50 100 200 500 1000 2000] [--reps 3]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from cls_ml import logit, memory_predict, meta_inputs, normalize
from conformal import OUTCOMES, outcomes
from data import RESULTS, eval_sets, ptbxl_splits
from evaluate import Calibrator, conformal_quantile, ece
from labels import CLASSES

SPLITS = ["ningbo", "chapman_shaoxing", "georgia", "cpsc_2018", "cpsc_2018_extra"]
EXPERTS = ["resnet1d", "lgbm", "kan"]
METHODS = ["none", "platt", "stored", "memory", "linear", "knn", "lgbm"]
GRID_C = [0.001, 0.01, 0.1]
GRID_K = [5, 10, 20]  # neighbours of the local memory for the tuned variants (memory_k, knn)
GRID_LEAVES = [4, 8, 16]  # LightGBM on the source logit and the embedding


def aurocs(y, z):
    """AUROC of every column from mid-ranks; nan where a class has no positive or no negative record."""
    n, n1 = len(y), y.sum(0)
    r = rankdata(z, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * y).sum(0) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))


def average_precision(y, z):
    out = []
    for j in range(y.shape[1]):
        o = np.argsort(-z[:, j])
        hit = y[o, j]
        out.append((np.cumsum(hit) / np.arange(1, len(hit) + 1) * hit).sum() / hit.sum() if hit.sum() else np.nan)
    return np.array(out)


def local_memory(Gm, Ym, Gq, k, exclude_self=False, temperature=0.05):
    """Similarity-weighted labels of the k nearest local records -> logits (queries x classes)."""
    S = Gq @ Gm.T
    if exclude_self:
        np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    s = np.take_along_axis(S, idx, 1)
    w = np.exp((s - s.max(1, keepdims=True)) / temperature)
    w /= w.sum(1, keepdims=True)
    return logit((np.einsum("nk,nkc->nc", w, Ym[idx]) * k + Ym.mean(0)) / (k + 1))


class MetaModel:
    """The meta-model of one seed, refitted on the validation fold exactly as in cls_ml.py."""

    def __init__(self, seed, sets, ytr):
        self.seed, self.ytr = seed, ytr
        self.Gm = normalize(np.load(RESULTS / "resnet1d" / seed / "train_emb.npy"))
        yv = sets["val"][2]
        self.models = {}
        inputs = self.inputs("val", np.arange(len(yv)), self.Gm, ytr)
        for j in range(yv.shape[1]):
            if yv[:, j].sum() < 10:
                continue
            X = meta_inputs(*inputs, j)
            sc = StandardScaler().fit(X)
            self.models[j] = (sc, LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X), yv[:, j]))

    def inputs(self, split, rows, Gm, Ym):
        G = normalize(np.load(RESULTS / "resnet1d" / self.seed / f"{split}_emb.npy"))[rows]
        Pm, fam = memory_predict(Gm, Ym, G, 50)
        experts = [np.load(RESULTS / e / self.seed / f"{split}_logit.npy")[rows] for e in EXPERTS]
        nov = [np.load(RESULTS / "anomaly" / m / f"{split}_score.npy")[rows] for m in ("iforest", "mahalanobis")]
        return experts, logit(Pm), fam, nov

    def predict(self, split, rows, G_local, Y_local, classes):
        """Logits for the given rows with the local records added to the memory bank."""
        inputs = self.inputs(split, rows, np.vstack([self.Gm, G_local]), np.vstack([self.ytr, Y_local]))
        out = np.zeros((len(rows), len(classes)))
        for k, j in enumerate(classes):
            if j in self.models:
                sc, m = self.models[j]
                out[:, k] = m.decision_function(sc.transform(meta_inputs(*inputs, j)))
            else:
                out[:, k] = inputs[0][0][:, j]
        return out


def fit_predict(method, tr, te, y, Z, Zloc, Gs, C):
    """Fit one class on the rows tr of the local sample and return logits for te (None = the test records)."""
    if method == "platt":
        m = LogisticRegression(C=1e4, max_iter=1000).fit(Z["c"][tr, None], y[tr])
        return m.decision_function(Z["c"][te, None] if te is not None else Z["t"][:, None])
    if method == "memory":
        m = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[Z["c"][tr], Zloc["c"][tr]], y[tr])
        return m.decision_function(np.c_[Z["c"][te], Zloc["c"][te]] if te is not None else np.c_[Z["t"], Zloc["t"]])
    if method == "knn":  # local memory alone, Platt-scaled on the local sample
        m = LogisticRegression(C=1e4, max_iter=1000).fit(Zloc["c"][tr, None], y[tr])
        return m.decision_function(Zloc["c"][te, None] if te is not None else Zloc["t"][:, None])
    if method == "lgbm":
        import lightgbm as lgb
        Xtr = np.c_[Z["c"][tr], Gs["c"][tr]]
        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=C, min_child_samples=10,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=0, n_jobs=1,
                               verbose=-1).fit(Xtr, y[tr])
        X = np.c_[Z["c"][te], Gs["c"][te]] if te is not None else np.c_[Z["t"], Gs["t"]]
        return m.predict(X, raw_score=True)
    m = LogisticRegression(C=C, max_iter=3000).fit(np.c_[Z["c"][tr], Gs["c"][tr]], y[tr])
    return m.decision_function(np.c_[Z["c"][te], Gs["c"][te]] if te is not None else np.c_[Z["t"], Gs["t"]])


def fold_local_memory(Graw, Yc, tr, te, k):
    """Local-memory logits built from the training rows of one fold only (no label of a held-out row is used).
    Rows of tr retrieve from tr with leave-one-out; rows of te retrieve from tr. Returns an array over all rows."""
    Z = np.zeros(Yc.shape)
    kk = min(k, len(tr) - 2)
    Z[tr] = local_memory(Graw[tr], Yc[tr], Graw[tr], kk, exclude_self=True)
    Z[te] = local_memory(Graw[tr], Yc[tr], Graw[te], kk)
    return Z


def adapt(method, Yc, Zc, Zt, Zc_loc, Zt_loc, Gc, Gt, p_source, a, rng_seed, Graw=None, k=None, Gt_raw=None):
    """-> probabilities on the test records and out-of-fold probabilities on the local sample, per class.
    With a.fold_memory the local-memory input of the out-of-fold models is rebuilt inside every fold (Graw, k)."""
    n_cls = Yc.shape[1]
    Pt, Pc = p_source["t"].copy(), p_source["c"].copy()
    fit = [j for j in range(n_cls) if a.min_fit <= Yc[:, j].sum() <= len(Yc) - a.min_fit]
    folds = {j: list(StratifiedKFold(5, shuffle=True, random_state=rng_seed).split(Zc, Yc[:, j])) for j in fit}
    tuned_k = method == "knn" or (method == "memory" and getattr(a, "tune_k", False))
    grid = GRID_C if method == "linear" else GRID_LEAVES if method == "lgbm" else GRID_K if tuned_k else [None]
    fold_mem = method in ("memory", "knn") and (getattr(a, "fold_memory", False) or tuned_k)
    best, best_loss = None, np.inf
    for C in grid:
        oof = np.zeros((len(Yc), n_cls))
        for j in fit:
            Z, Gs = {"c": Zc[:, j], "t": Zt[:, j]}, {"c": Gc, "t": Gt}
            for tr, te in folds[j]:
                zl = fold_local_memory(Graw, Yc, tr, te, C if tuned_k else k)[:, j] if fold_mem else Zc_loc[:, j]
                Zl = {"c": zl, "t": Zt_loc[:, j]}
                oof[te, j] = fit_predict(method, tr, te, Yc[:, j], Z, Zl, Gs, C)
        p = expit(oof[:, fit]).clip(1e-7, 1 - 1e-7)
        loss = -np.mean(Yc[:, fit] * np.log(p) + (1 - Yc[:, fit]) * np.log(1 - p)) if fit else 0.0
        if loss < best_loss:
            best, best_loss, best_oof = C, loss, oof
    if tuned_k:  # local memory of the final fit with the chosen number of neighbours
        Zc_loc = local_memory(Graw, Yc, Graw, best, exclude_self=True)
        Zt_loc = local_memory(Graw, Yc, Gt_raw, best)
    for j in fit:
        Z, Zl, Gs = {"c": Zc[:, j], "t": Zt[:, j]}, {"c": Zc_loc[:, j], "t": Zt_loc[:, j]}, {"c": Gc, "t": Gt}
        Pt[:, j] = expit(fit_predict(method, np.arange(len(Yc)), None, Yc[:, j], Z, Zl, Gs, best))
        Pc[:, j] = expit(best_oof[:, j])
    return Pt, Pc, best


def run(a):
    sets = eval_sets()
    ytr = ptbxl_splits()["train"][2]
    yv = sets["val"][2]
    rows = []
    for d in sorted((RESULTS / a.arm).glob("seed*")):
        seed = d.name
        cal = Calibrator(np.load(d / "val_logit.npy"), yv, a.alpha)
        meta = MetaModel(seed, sets, ytr) if "stored" in a.methods else None
        rng = np.random.default_rng(int(seed.replace("seed", "")))
        for split in SPLITS:
            y = sets[split][2]
            z = np.load(d / f"{split}_logit.npy")
            valid = [j for j in range(y.shape[1]) if a.min_pos <= y[:, j].sum() < len(y)]
            Y, Z = y[:, valid].astype(float), z[:, valid].astype(float)
            G = normalize(np.load(RESULTS / "resnet1d" / seed / f"{split}_emb.npy")).astype(np.float64)
            P0 = np.stack([cal.calibrated(z[:, j], j) for j in valid], 1)
            nsr = valid.index(CLASSES.index("NSR")) if CLASSES.index("NSR") in valid else None
            for n in a.n:
                if n >= len(Y) // 2:
                    continue
                for rep in range(a.reps):
                    idx = rng.permutation(len(Y))
                    c, t = idx[:n], idx[n:]
                    k = int(np.clip(n // 10, 5, 20))
                    Zc_loc = local_memory(G[c], Y[c], G[c], k, exclude_self=True)
                    Zt_loc = local_memory(G[c], Y[c], G[t], k)
                    sc = StandardScaler().fit(G[c])
                    Gc, Gt = sc.transform(G[c]), sc.transform(G[t])
                    source = {"c": P0[c], "t": P0[t]}
                    for method in a.methods:
                        chosen = None
                        if method == "none":
                            Pt, Pc, score = P0[t], P0[c], Z[t]
                        elif method == "stored":
                            zs = meta.predict(split, t, G[c].astype(np.float32), y[c], valid)
                            Pt = np.stack([cal.calibrated(zs[:, i], j) for i, j in enumerate(valid)], 1)
                            Pc, score = P0[c], zs  # the local records themselves are in the memory: source scores
                        else:
                            Pt, Pc, chosen = adapt(method, Y[c], Z[c], Z[t], Zc_loc, Zt_loc, Gc, Gt, source, a, rep,
                                                   Graw=G[c], k=k, Gt_raw=G[t])
                            score = logit(Pt)
                        au, ap = aurocs(Y[t], score), average_precision(Y[t], score)
                        e = np.array([ece(Y[t, i], Pt[:, i]) for i in range(len(valid))])
                        sets_rows = []
                        for i in range(len(valid)):
                            s = np.where(Y[c, i] == 1, 1 - Pc[:, i], Pc[:, i])
                            q0 = conformal_quantile(s[Y[c, i] == 0], a.alpha)
                            q1 = conformal_quantile(s[Y[c, i] == 1], a.alpha)
                            sets_rows.append(outcomes(Pt[:, i], Y[t, i], q0, q1))
                        r = dict(seed=seed, split=split, n=n, rep=rep, method=method, n_classes=len(valid),
                                 auroc=np.nanmean(au), auprc=np.nanmean(ap), ece=e.mean(), C=chosen,
                                 nsr_auroc=au[nsr] if nsr is not None else np.nan,
                                 nsr_ece=e[nsr] if nsr is not None else np.nan)
                        r.update(pd.DataFrame(sets_rows)[OUTCOMES].mean().to_dict())
                        rows.append(r)
            print(f"{seed} {split} done", flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / a.arm / a.out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / a.arm / a.out, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print(df.groupby(["split", "n", "method"])[["auroc", "ece", "coverage_pos", "uncertain"]].mean().round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[50, 100, 200, 500, 1000, 2000])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--min_pos", type=int, default=30)
    ap.add_argument("--min_fit", type=int, default=5)
    ap.add_argument("--fold_memory", action="store_true",
                    help="rebuild the local memory inside every cross-fitting fold")
    ap.add_argument("--out", default="local_learning.csv")
    ap.add_argument("--arm", default="cls_ml", help="base model; 'stored' needs cls_ml")
    ap.add_argument("--tune_k", action="store_true", help="memory: choose k from GRID_K by out-of-fold log-loss")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
