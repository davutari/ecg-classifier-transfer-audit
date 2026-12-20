"""Mondrian prediction sets with an untouched calibration half.

A fusion meta-model cross-fitted on the PTB-XL validation fold, with Platt scaling and conformal quantiles taken from
the same fold's out-of-fold outputs and test outputs from a model refitted on the whole fold, is not covered by
split-conformal guarantees. Here the validation fold is
split by patient into a fitting half A and a calibration half B:
  fusion (ablation_experts): per seed, the per-class logistic meta-model on the three expert logits is fitted on A
                             only; the seed ensemble (mean logit) is then calibrated on B
  resnet1d                   : nothing is fitted on the fold, so Platt and quantiles are taken from B (same half as
                             the fusion, for a like-for-like comparison) and, for reference, from the whole fold
Platt scaling and the Mondrian quantiles are both fitted on B. Platt is monotone per class, so the set rule is a
threshold on the ranks of the B scores and the label-conditional guarantee holds for any target exchangeable with B,
that is for the internal test fold; for the external databases the coverage is empirical.
Five random patient splits. Classes: at least 30 positives in the target set. A class whose B fold has fewer
than ceil(1/alpha) - 1 positives gets q1 = 1 (label 1 is never excluded); such classes are counted as forced.
Output: results/experiments/conformal_split.csv (split x arm x calibration x target, class-macro)
        results/experiments/conformal_split_classes.csv (per class)
Usage: [ECG_CONFIRMATION=1] python conformal_split.py
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import RESULTS, eval_sets
from evaluate import conformal_quantile, platt
from labels import CLASSES
from scipy.special import expit

EXPERTS = ["resnet1d", "lgbm", "kan"]


def seeds(arm):
    return sorted(p for p in (RESULTS / arm).glob("seed*") if (p / "val_logit.npy").exists())


def fusion_logits(A, yv, targets):
    """Seed-ensemble logits of the expert fusion with the meta-model fitted on the rows A of the validation fold."""
    out = {k: [] for k in targets}
    for s in seeds("ablation_experts"):
        ex = {k: [np.load(RESULTS / e / s.name / f"{k}_logit.npy") for e in EXPERTS] for k in targets}
        z = {k: np.zeros_like(ex[k][0], dtype=np.float64) for k in targets}
        for j in range(yv.shape[1]):
            Xa = np.column_stack([e[A, j] for e in ex["val"]])
            if yv[A, j].sum() < 5:
                for k in targets:
                    z[k][:, j] = ex[k][0][:, j]
                continue
            sc = StandardScaler().fit(Xa)
            m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xa), yv[A, j])
            for k in targets:
                z[k][:, j] = m.decision_function(sc.transform(np.column_stack([e[:, j] for e in ex[k]])))
        for k in targets:
            out[k].append(z[k])
    return {k: np.mean(v, 0) for k, v in out.items()}


def ens(arm, k):
    return np.mean([np.load(s / f"{k}_logit.npy") for s in seeds(arm)], 0)


def sets_outcomes(zc, yc, zt, yt, alpha):
    """Platt + Mondrian quantiles fitted on (zc, yc), applied to zt -> per-class outcome dicts."""
    a, b = platt(zc, yc)
    pc, pt = expit(a * zc + b), expit(a * zt + b)
    s = np.where(yc == 1, 1 - pc, pc)
    q0 = conformal_quantile(s[yc == 0], alpha)
    q1 = conformal_quantile(s[yc == 1], alpha)
    in0, in1 = pt <= q0, (1 - pt) <= q1
    pos, neg = yt == 1, yt == 0
    return dict(coverage_pos=in1[pos].mean(), coverage_neg=in0[neg].mean(), uncertain=(in0 & in1).mean(),
                empty=(~in0 & ~in1).mean(), forced=float(q1 >= 1.0), n_cal_pos=int(yc.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--min_pos", type=int, default=30)
    a = ap.parse_args()
    S = eval_sets()
    targets = [k for k in S if k != "st_petersburg_incart"]
    _, mv, yv = S["val"]
    pat = mv["patient"].to_numpy()
    upat = np.unique(pat)
    rows, crow = [], []
    z_res = {k: ens("resnet1d", k) for k in targets}
    for sp in range(a.splits):
        rng = np.random.default_rng(1000 + sp)
        half = set(rng.permutation(upat)[: len(upat) // 2])
        A = np.array([p in half for p in pat])
        B = ~A
        z_fus = fusion_logits(A, yv, targets)
        variants = {("fusion", "B"): (z_fus, B), ("resnet1d", "B"): (z_res, B),
                    ("resnet1d", "whole fold"): (z_res, np.ones(len(yv), bool))}
        for (arm, calib), (Z, cal) in variants.items():
            for k in targets:
                if k == "val":
                    continue
                y = S[k][2]
                per = []
                for j in range(y.shape[1]):
                    if not (a.min_pos <= y[:, j].sum() < len(y)):
                        continue
                    o = sets_outcomes(Z["val"][cal, j], yv[cal, j], Z[k][:, j], y[:, j], a.alpha)
                    o.update(split=sp, arm=arm, calibration=calib, target=k, cls=CLASSES[j])
                    per.append(o)
                crow += per
                d = pd.DataFrame(per)
                rows.append(dict(split=sp, arm=arm, calibration=calib, target=k, n_classes=len(d),
                                 n_forced=int(d.forced.sum()),
                                 **d[["coverage_pos", "coverage_neg", "uncertain", "empty"]].mean().to_dict(),
                                 coverage_pos_unforced=d.loc[d.forced == 0, "coverage_pos"].mean(),
                                 uncertain_unforced=d.loc[d.forced == 0, "uncertain"].mean()))
        print(f"split {sp} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "conformal_split.csv", index=False)
    pd.DataFrame(crow).to_csv(RESULTS / "conformal_split_classes.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.groupby(["arm", "calibration", "target"])[
            ["n_classes", "n_forced", "coverage_pos", "coverage_neg", "uncertain", "empty", "coverage_pos_unforced",
             "uncertain_unforced"]].mean().round(3))


if __name__ == "__main__":
    main()
