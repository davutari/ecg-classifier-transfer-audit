"""Conformal prediction sets under database shift.

Label-free with respect to the target: only PTB-XL validation labels and the UNLABELLED records of the target
database are used. For every class the prediction set is a subset of {0, 1}; label y is included when the
non-conformity score s(x, y) = 1 - p(y | x) (Platt-calibrated probability) does not exceed the quantile of its cell.

Methods
  marginal : one quantile per class from all validation records (split conformal)
  mondrian : one quantile per class and label (label-conditional conformal; Vovk 2012)
  weighted : Mondrian with covariate-shift weights (Tibshirani et al 2019). A logistic domain classifier separates
             validation from target records, w(x) = d(x) / (1 - d(x)) * n_val / n_target, clipped. Within a cell the
             quantile is taken from the weighted validation scores plus a point mass w(x_test) at +infinity.
               test_weight = point : the weight of the test record itself (exact; the quantile differs by record)
               test_weight = mean  : the mean target weight (approximation of the first analysis; ablation only)
Weight spaces
  embedding : network embeddings (those of the arm, or those of --emb_arm for arms without embeddings)
  features  : the 174 handcrafted features
  union     : the larger of the two quantiles in every cell, i.e. the union of the two prediction sets

Outcomes per class (macro-averaged afterwards)
  coverage_pos : positives whose set contains 1;  decisive_pos : positives with the set {1}
  coverage_neg : negatives whose set contains 0;  decisive_neg : negatives with the set {0}
  uncertain    : records with the set {0, 1};  empty : records with the empty set;  set_size : mean set size
  forced_pos   : records for which label 1 cannot be excluded whatever the score (infinite quantile)

Outputs (results/experiments/<arm>/)
  conformal.csv              seed x split x class x variant at the nominal level (alpha = 0.1)
  conformal_curve.csv        seed x split x variant x alpha, class-macro, for all classes and for the classes with
                             calibration support (at least --min_pos positives in the validation fold)
  weighted_calibration.csv   seed x split x class x weight space: ECE of Platt, Platt + EM and weighted Platt
  conformal_sensitivity.csv  (--sensitivity) domain-classifier C x clipping threshold, class-macro, with weight
                             diagnostics (domain AUROC, effective validation sample size, clipped share)
Usage: python conformal.py --arm resnet1d [cls_ml memory ...] [--sensitivity]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from data import PTBXL_SPLITS, RESULTS, eval_sets
from evaluate import Calibrator, conformal_quantile, ece
from labels import CLASSES
from train_classic import feature_table

ALPHAS = [0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30]
GRID_C = [0.01, 0.1, 1.0]
GRID_CLIP = [5.0, 10.0, 20.0, 50.0]
SPACES = ["embedding", "features"]
OUTCOMES = ["coverage_pos", "coverage_neg", "decisive_pos", "decisive_neg", "uncertain", "empty", "set_size",
            "forced_pos"]


def representation(seed_dir, split, meta, space, emb_arm="resnet1d"):
    if space == "embedding":
        f = seed_dir / f"{split}_emb.npy"
        if not f.exists():
            f = RESULTS / emb_arm / seed_dir.name / f"{split}_emb.npy"
        return np.load(f).astype(np.float32)
    k = "ptbxl" if split in PTBXL_SPLITS else split
    return np.nan_to_num(feature_table(k).loc[meta["record"].values].to_numpy(np.float32), nan=0.0)


def domain_weights(Hv, Ht, clip=20.0, C=0.1, seed=0):
    """-> validation weights, target weights, AUROC of the domain classifier (how separable the databases are)."""
    sc = StandardScaler().fit(np.vstack([Hv, Ht]))
    d = np.r_[np.zeros(len(Hv)), np.ones(len(Ht))]
    m = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(sc.transform(np.vstack([Hv, Ht])), d)
    pv = m.predict_proba(sc.transform(Hv))[:, 1].clip(1e-4, 1 - 1e-4)
    pt = m.predict_proba(sc.transform(Ht))[:, 1].clip(1e-4, 1 - 1e-4)
    ratio = len(Hv) / len(Ht)
    return (np.clip(pv / (1 - pv) * ratio, 0, clip), np.clip(pt / (1 - pt) * ratio, 0, clip),
            roc_auc_score(d, np.r_[pv, pt]))


def cell_quantiles(s, w, w_test, alpha):
    """Weighted conformal quantile of one cell for each test weight (Tibshirani et al 2019).

    s, w: scores and weights of the validation records in the cell; w_test: array of test weights. Returns the
    smallest score whose cumulative weight reaches (1 - alpha) of the total mass including the test point, and 1.0
    (the largest possible score, so that the label is always included) when that mass cannot be reached."""
    w_test = np.atleast_1d(np.asarray(w_test, float))
    if len(s) == 0:
        return np.ones(len(w_test))
    o = np.argsort(s)
    s, cum = s[o], np.cumsum(w[o])
    k = np.searchsorted(cum, (1 - alpha) * (cum[-1] + w_test) * (1 - 1e-12), side="left")
    return np.where(k < len(s), s[np.minimum(k, len(s) - 1)], 1.0)


def outcomes(p, y, q0, q1):
    """p: calibrated probability of the positive label; q0, q1: quantiles (scalars or one value per record)."""
    in0, in1 = p <= q0, (1 - p) <= q1
    pos, neg = y == 1, y == 0
    return dict(coverage_pos=in1[pos].mean(), coverage_neg=in0[neg].mean(),
                decisive_pos=(in1 & ~in0)[pos].mean(), decisive_neg=(in0 & ~in1)[neg].mean(),
                uncertain=(in0 & in1).mean(), empty=(~in0 & ~in1).mean(),
                set_size=(in0.astype(int) + in1.astype(int)).mean(),
                forced_pos=float(np.mean(np.broadcast_to(q1, p.shape) >= 1.0)))


def variants(sv, yv, weights, alpha, test_weights=("point", "mean")):
    """All prediction-set rules for one class. sv, yv: validation scores and labels of the class; weights:
    {space: (validation weights, target weights)}. -> {(method, weight_space, test_weight): (q0, q1)}"""
    neg, pos = yv == 0, yv == 1
    qm = conformal_quantile(sv, alpha)
    out = {("marginal", "none", "none"): (qm, qm),
           ("mondrian", "none", "none"): (conformal_quantile(sv[neg], alpha), conformal_quantile(sv[pos], alpha))}
    for tw in test_weights:
        q = {}
        for space, (wv, wt) in weights.items():
            t = wt if tw == "point" else np.array([wt.mean()])
            q[space] = (cell_quantiles(sv[neg], wv[neg], t, alpha), cell_quantiles(sv[pos], wv[pos], t, alpha))
            out[("weighted", space, tw)] = q[space]
        if len(q) > 1:
            out[("weighted", "union", tw)] = tuple(np.maximum.reduce([v[i] for v in q.values()]) for i in (0, 1))
    return out


def seed_dirs(arm):
    return [d for d in sorted((RESULTS / arm).glob("seed*")) if (d / "val_logit.npy").exists()]


def macro(rows, keys):
    """Class-macro means of per-class rows, for all classes and for the classes with calibration support."""
    df = pd.DataFrame(rows)
    out = []
    for name, part in (("all", df), ("supported", df[df.supported])):
        if len(part):
            g = part.groupby(keys, sort=False)[OUTCOMES].mean().reset_index()
            g["n_classes"] = part.groupby(keys, sort=False)["class"].nunique().values
            g.insert(0, "classes", name)
            out.append(g)
    return pd.concat(out, ignore_index=True)


def prepare(d, sets, a):
    zv = np.load(d / "val_logit.npy")
    yv = sets["val"][2]
    cal = Calibrator(zv, yv, a.alpha)
    pv = np.stack([cal.calibrated(zv[:, j], j) for j in range(zv.shape[1])], 1)
    sv = np.where(yv == 1, 1 - pv, pv)  # non-conformity of the true label
    Hv = {s: representation(d, "val", sets["val"][1], s, a.emb_arm) for s in SPACES}
    return zv, yv, cal, sv, Hv


def targets(d, sets):
    for split, (_, meta, y) in sets.items():
        if split in ("val", "st_petersburg_incart") or not (d / f"{split}_logit.npy").exists():
            continue
        yield split, meta, y, np.load(d / f"{split}_logit.npy")


def run(arm, a):
    sets = eval_sets()
    per_class, curve, calib = [], [], []
    for d in seed_dirs(arm):
        zv, yv, cal, sv, Hv = prepare(d, sets, a)
        for split, meta, y, z in targets(d, sets):
            W = {s: domain_weights(Hv[s], representation(d, split, meta, s, a.emb_arm)) for s in SPACES}
            weights = {s: W[s][:2] for s in SPACES}
            valid = [j for j in range(y.shape[1]) if a.min_pos <= y[:, j].sum() < len(y)]
            rows = []
            for j in valid:
                p = cal.calibrated(z[:, j], j)
                base = dict(seed=d.name, split=split, class_index=j, n_pos=int(y[:, j].sum()),
                            n_val_pos=int(yv[:, j].sum()), supported=bool(yv[:, j].sum() >= a.min_pos))
                base["class"] = CLASSES[j]
                for alpha in ALPHAS:
                    for (method, space, tw), (q0, q1) in variants(sv[:, j], yv[:, j], weights, alpha).items():
                        rows.append(dict(base, alpha=alpha, method=method, weight_space=space, test_weight=tw,
                                         **outcomes(p, y[:, j], q0, q1)))
                for s in SPACES:  # weighted Platt: logistic regression on validation with domain weights
                    p_w = p
                    if 0 < yv[:, j].sum() < len(yv):
                        lr = LogisticRegression(C=1e4, max_iter=1000).fit(zv[:, [j]], yv[:, j],
                                                                          sample_weight=W[s][0] + 1e-6)
                        p_w = lr.predict_proba(z[:, [j]])[:, 1]
                    calib.append(dict(base, weight_space=s, domain_auroc=W[s][2], ece_platt=ece(y[:, j], p),
                                      ece_em=ece(y[:, j], expit(cal.em_logit(z[:, j], j))),
                                      ece_weighted_platt=ece(y[:, j], p_w)))
            per_class += [r for r in rows if abs(r["alpha"] - a.alpha) < 1e-9]
            curve.append(macro(rows, ["seed", "split", "alpha", "method", "weight_space", "test_weight"]))
        print(f"{arm} {d.name} done", flush=True)
    out = RESULTS / arm
    pc = pd.DataFrame(per_class).drop(columns=["alpha"])
    pc.to_csv(out / "conformal.csv", index=False)
    cv = pd.concat(curve, ignore_index=True)
    cv.insert(4, "nominal", 1 - cv.alpha)
    cv.to_csv(out / "conformal_curve.csv", index=False)
    pd.DataFrame(calib).to_csv(out / "weighted_calibration.csv", index=False)
    g = pc.groupby(["method", "weight_space", "test_weight", "split", "seed"])[OUTCOMES].mean()
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(g.groupby(["method", "weight_space", "test_weight", "split"]).mean().round(3))


def sensitivity(arm, a):
    """Pre-specified grid: regularisation of the domain classifier x clipping threshold of the weights."""
    sets = eval_sets()
    out = []
    for d in seed_dirs(arm):
        zv, yv, cal, sv, Hv = prepare(d, sets, a)
        for split, meta, y, z in targets(d, sets):
            Ht = {s: representation(d, split, meta, s, a.emb_arm) for s in SPACES}
            valid = [j for j in range(y.shape[1]) if a.min_pos <= y[:, j].sum() < len(y)]
            P = {j: cal.calibrated(z[:, j], j) for j in valid}
            for C in GRID_C:
                for clip in GRID_CLIP:
                    W = {s: domain_weights(Hv[s], Ht[s], clip=clip, C=C) for s in SPACES}
                    rows = []
                    for j in valid:
                        base = dict(seed=d.name, split=split, C=C, clip=clip,
                                    supported=bool(yv[:, j].sum() >= a.min_pos))
                        base["class"] = CLASSES[j]
                        v = variants(sv[:, j], yv[:, j], {s: W[s][:2] for s in SPACES}, a.alpha, ("point",))
                        for (method, space, tw), (q0, q1) in v.items():
                            if method == "weighted":
                                rows.append(dict(base, weight_space=space, **outcomes(P[j], y[:, j], q0, q1)))
                    m = macro(rows, ["seed", "split", "C", "clip", "weight_space"])
                    for s in SPACES:  # diagnostics of the weights
                        wv, wt, auc = W[s]
                        sel = m.weight_space == s
                        m.loc[sel, "domain_auroc"] = auc
                        m.loc[sel, "ess_val"] = wv.sum() ** 2 / (wv ** 2).sum()  # effective validation sample size
                        m.loc[sel, "mean_target_weight"] = wt.mean()
                        m.loc[sel, "target_clipped"] = (wt >= clip).mean()  # share of target records at the clip
                    out.append(m)
        print(f"{arm} {d.name} done", flush=True)
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RESULTS / arm / "conformal_sensitivity.csv", index=False)
    g = df[df.classes == "all"].groupby(["weight_space", "C", "clip", "split"])[["coverage_pos", "uncertain"]].mean()
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(g.round(3).unstack("split"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", default=["resnet1d"])
    ap.add_argument("--min_pos", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--emb_arm", default="resnet1d", help="source of embeddings for arms that did not save their own")
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args()
    for arm in a.arm:
        (sensitivity if a.sensitivity else run)(arm, a)


if __name__ == "__main__":
    main()
