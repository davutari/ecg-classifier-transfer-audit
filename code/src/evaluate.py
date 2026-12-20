"""Evaluate all seeds of one or more arms (all standard metrics, see metrics.py).

Everything that is tuned (thresholds, temperature, Platt, isotonic, EM prior) is fitted on the PTB-XL validation fold
ONLY; the internal test fold and the external databases are evaluated without tuning. Prediction sets are evaluated
by conformal.py; the Calibrator below also holds the split-conformal quantiles that other scripts use.

Outputs (results/experiments/<arm>/):
  metrics_per_class.csv   seed x split x class x calibration: binary, ranking and calibration metrics
  metrics_multilabel.csv  seed x split: multi-label metrics (macro/micro/weighted F1, Hamming loss, LRAP, ...)
  metrics_summary.csv     split x calibration: class-macro means, mean and SD across seeds
  metrics_ci.csv          seed ensemble (mean logit): 95% bootstrap confidence intervals
Usage: python evaluate.py --arm resnet1d [lgbm ...] [--task common] [--min_pos 30] [--alpha 0.1] [--B 1000]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score

import metrics as M
from data import PTBXL_SPLITS, RESULTS, eval_sets, task_classes


def ece(y, p, n_bins=15):
    return M.calibration(y, p, n_bins)["ece"]


def temperature(z, y):
    def nll(log_t):
        p = expit(z / np.exp(log_t)).clip(1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def platt(z, y):
    """a*z + b on the logit (Platt 1999); corrects the logit shift caused by the positively weighted loss."""
    if y.sum() == 0 or y.sum() == len(y):
        return 1.0, float(np.log((y.mean() + 1e-4) / (1 - y.mean() + 1e-4)))
    m = LogisticRegression(C=1e4, max_iter=1000).fit(z.reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def f1_threshold(p, y):
    """Decision threshold that maximises F1 on (p, y); a record is called positive when p >= threshold.

    Every cut point between distinct scores is a candidate. Until 2026-11-15 the candidates were 200 quantiles of
    the scores between 0.5 and 0.999, so that at most half of the records could be called positive; for a class
    with a prevalence above about 40% (sinus rhythm in PTB-XL, 76%) the maximum lies outside that grid."""
    precision, recall, cuts = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(cuts[int(np.argmax(f1))])


def conformal_quantile(scores, alpha):
    """Split-conformal quantile: the k-th smallest score with k = ceil((n + 1)(1 - alpha)); 1.0 (the largest possible
    score, so that the label is always included) when k > n."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha) * (1 - 1e-12)))
    return float(np.sort(scores)[k - 1]) if 0 < k <= n else 1.0


class Calibrator:
    """Per-class transformations fitted on the validation fold."""

    def __init__(self, z, y, alpha):
        self.T, self.iso, self.threshold, self.q_marginal, self.q_mondrian, self.ab = [], [], [], [], [], []
        self.prior = y.mean(0).clip(1e-4, 1 - 1e-4)  # source prevalence (for EM adaptation)
        for j in range(y.shape[1]):
            zj, yj = z[:, j], y[:, j]
            self.T.append(temperature(zj, yj))
            self.ab.append(platt(zj, yj))
            self.iso.append(IsotonicRegression(out_of_bounds="clip").fit(expit(zj), yj))
            self.threshold.append(f1_threshold(expit(zj), yj) if yj.sum() else 0.5)
            pt = expit(self.platt_logit(zj, j))
            s = np.where(yj == 1, 1 - pt, pt)  # non-conformity = 1 - p(true label)
            self.q_marginal.append(conformal_quantile(s, alpha))
            self.q_mondrian.append((conformal_quantile(s[yj == 0], alpha), conformal_quantile(s[yj == 1], alpha)))

    def platt_logit(self, z, j):
        a, b = self.ab[j]
        return a * z + b

    def calibrated(self, z, j):
        """Calibrated probability (Platt) used for conformal and selective prediction."""
        return expit(self.platt_logit(z, j))

    def prob(self, z, j, kind):
        if kind == "raw":
            return expit(z)
        if kind == "temperature":
            return expit(z / self.T[j])
        if kind == "platt":
            return self.calibrated(z, j)
        if kind == "em":
            return expit(self.em_logit(z, j))
        return self.iso[j].predict(expit(z))

    def em_logit(self, z, j, n_iter=100):
        """Label-shift adaptation (Saerens et al 2002): the target prevalence is estimated by EM from the
        unlabelled target predictions; the Platt-calibrated logit is shifted by the prior ratio."""
        zt = self.platt_logit(z, j)
        ps = self.prior[j]
        pt = ps
        for _ in range(n_iter):
            shift = np.log(pt / (1 - pt)) - np.log(ps / (1 - ps))
            new = float(np.clip(expit(zt + shift).mean(), 1e-4, 1 - 1e-4))
            if abs(new - pt) < 1e-6:
                break
            pt = new
        return zt + np.log(pt / (1 - pt)) - np.log(ps / (1 - ps))


def conformal(pt, y, q0, q1):
    """Binary prediction set: label 0 included if pt <= q0, label 1 included if 1-pt <= q1."""
    in0, in1 = pt <= q0, (1 - pt) <= q1
    covered = np.where(y == 1, in1, in0)
    return dict(coverage=covered.mean(),
                coverage_pos=covered[y == 1].mean() if y.sum() else np.nan,
                coverage_neg=covered[y == 0].mean() if (y == 0).any() else np.nan,
                set_size=(in0.astype(int) + in1.astype(int)).mean(),
                uncertain_rate=(in0 & in1).mean())


CALIBRATIONS = ["raw", "temperature", "platt", "isotonic", "em"]


def class_metrics(y, z, cal, j):
    rows = []
    for kind in CALIBRATIONS:
        p = cal.prob(z, j, kind)
        r = dict(calibration=kind, mean_p=float(p.mean()), **M.calibration(y, p))
        if kind == "raw":
            r.update(M.ranking(y, z))
            r.update(M.binary(y, expit(z), cal.threshold[j]))
        rows.append(r)
    return rows


def evaluate_arm(arm, task="common", min_pos=30, alpha=0.1, B=1000):
    arm = RESULTS / arm
    sets = {k: (m, y) for k, (_, m, y) in eval_sets(task).items()}
    classes = task_classes(task)
    rows, multi, ensemble = [], [], {}
    seeds = [d for d in sorted(arm.glob("seed*")) if (d / "val_logit.npy").exists()]
    for d in seeds:
        cal = Calibrator(np.load(d / "val_logit.npy"), sets["val"][1], alpha)
        for split, (meta, y) in sets.items():
            f = d / f"{split}_logit.npy"
            if not f.exists():
                continue
            z = np.load(f)
            assert len(z) == len(y), f"{f}: {len(z)} != {len(y)} (did the exclusion list change? run predict.py)"
            ensemble.setdefault(split, []).append(z)
            for j, c in enumerate(classes):
                n_pos = int(y[:, j].sum())
                if n_pos < min_pos or n_pos == len(y):
                    continue
                for r in class_metrics(y[:, j], z[:, j], cal, j):
                    r.update({"seed": d.name, "split": split, "class": c, "n": len(y), "n_pos": n_pos})
                    rows.append(r)
            m = M.multilabel(y, expit(z), cal.threshold, min_pos)
            m.update(seed=d.name, split=split, n=len(y))
            multi.append(m)
    if not rows:
        print(f"{arm.name}: no seeds to evaluate")
        return
    df = pd.DataFrame(rows)
    df.to_csv(arm / "metrics_per_class.csv", index=False)
    pd.DataFrame(multi).to_csv(arm / "metrics_multilabel.csv", index=False)
    numeric = [c for c in df.columns if df[c].dtype.kind == "f" and c not in ("tp", "fp", "tn", "fn")]
    summary = df.groupby(["split", "calibration", "seed"])[numeric].mean().groupby(["split", "calibration"]).agg(["mean", "std"])
    summary.columns = [f"{a_}_{b_}" for a_, b_ in summary.columns]
    summary.dropna(axis=1, how="all").to_csv(arm / "metrics_summary.csv")

    # seed ensemble + bootstrap CIs (patient-level on PTB-XL, record-level externally)
    if B > 0:
        zv = np.mean([np.load(d / "val_logit.npy") for d in seeds], 0)
        cal = Calibrator(zv, sets["val"][1], alpha)
        ci = []
        for split, zs in ensemble.items():
            meta, y = sets[split]
            z = np.mean(zs, 0)
            P = expit(z)
            valid = [j for j in range(y.shape[1]) if min_pos <= y[:, j].sum() < len(y)]
            if not valid:
                continue
            Ys = y[:, valid]
            Pc = np.stack([cal.calibrated(z[:, j], j) for j in valid], 1)
            Tc = P[:, valid] >= np.asarray(cal.threshold)[valid]

            def macro_auroc(i):
                return np.mean([roc_auc_score(Ys[i, j], z[i, valid[j]]) for j in range(len(valid))])

            def counts(i):
                tp = (Tc[i] & (Ys[i] == 1)).sum(0)
                fp = (Tc[i] & (Ys[i] == 0)).sum(0)
                fn = (~Tc[i] & (Ys[i] == 1)).sum(0)
                return tp, fp, fn

            fns = {
                "macro_auroc": macro_auroc,
                "macro_f1": lambda i: np.mean([2 * a / max(2 * a + b + c, 1) for a, b, c in zip(*counts(i))]),
                "micro_f1": lambda i: (lambda t: 2 * t[0].sum() / max(2 * t[0].sum() + t[1].sum() + t[2].sum(), 1))(counts(i)),
                "macro_ece_platt": lambda i: np.mean([ece(Ys[i, j], Pc[i, j]) for j in range(len(valid))]),
            }
            groups = meta["patient"].values if split in PTBXL_SPLITS else None
            for name, fn in fns.items():
                point = fn(np.arange(len(y)))
                lo, hi = M.bootstrap_ci(fn, len(y), B=B, groups=groups)
                ci.append(dict(split=split, metric=name, value=point, ci_low=lo, ci_high=hi, n_seeds=len(zs)))
        pd.DataFrame(ci).to_csv(arm / "metrics_ci.csv", index=False)

    show = ["auroc_mean", "auprc_mean", "f1_mean", "mcc_mean", "sensitivity_mean", "specificity_mean",
            "ece_mean", "brier_mean"]
    o = pd.read_csv(arm / "metrics_summary.csv")
    o = o[o.calibration == "raw"].set_index("split")[[c for c in show if c in o.columns]]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(f"== {arm.name} (raw, class-macro, mean over seeds)")
        print(o.round(3))
        print(pd.DataFrame(multi).groupby("split")[["macro_f1", "micro_f1", "hamming_loss", "subset_accuracy", "lrap"]].mean().round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, nargs="+")
    ap.add_argument("--min_pos", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--task", default="common", choices=["common", "superdiag", "all"])
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    for arm in a.arm:
        evaluate_arm(arm, a.task, a.min_pos, a.alpha, a.B)


if __name__ == "__main__":
    main()
