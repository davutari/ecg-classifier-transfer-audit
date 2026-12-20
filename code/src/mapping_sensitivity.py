"""Sensitivity of the external results to label mapping.

Mappings, applied to every external database, fusion seed ensemble (ablation_experts), calibration and Mondrian
quantiles from the whole PTB-XL validation fold as in evaluate.py:
  given        the harmonised labels as used in the paper
  afl_as_af    in Ningbo the flutter code is read as fibrillation (the source study merged the two rhythms):
               AF positive where the code occurs, AFL not evaluated in Ningbo
  merged_af    one class "AF or AFL" in every database, scored by the larger of the two calibrated probabilities
               (Mondrian quantiles of the merged class from the validation fold)
  drop_afl     AFL not evaluated anywhere
  sparse_out   classes whose prevalence in the database is below one fifth of their median prevalence across the six
               databases are left out; a prevalence that low more likely means the statement was not coded than
               that the finding was absent (missing annotation vs true negative)
Outcomes: macro AUROC, macro ECE, macro positive and negative coverage, uncertain share, number of classes.
Output: results/mapping_sensitivity.csv, results/mapping_prevalence.csv
Usage: python mapping_sensitivity.py
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from data import RESULTS, eval_sets
from evaluate import Calibrator, conformal_quantile, ece
from labels import CLASSES

ROOT = RESULTS.parents[1]
J = {c: i for i, c in enumerate(CLASSES)}
EXTERNAL = ["ningbo", "chapman_shaoxing", "georgia", "cpsc_2018", "cpsc_2018_extra"]


def ens(arm, k):
    return np.mean([np.load(p / f"{k}_logit.npy") for p in sorted((RESULTS / arm).glob("seed*"))
                    if (p / f"{k}_logit.npy").exists()], 0)


def score(cols, alpha=0.1):
    """cols: list of (y, p, q0, q1, z) -> macro outcomes."""
    out = dict(n_classes=len(cols))
    out["auroc"] = np.mean([roc_auc_score(y, z) for y, p, q0, q1, z in cols])
    out["ece"] = np.mean([ece(y, p) for y, p, q0, q1, z in cols])
    cp, cn, un = [], [], []
    for y, p, q0, q1, z in cols:
        in0, in1 = p <= q0, (1 - p) <= q1
        cp.append(in1[y == 1].mean())
        cn.append(in0[y == 0].mean())
        un.append((in0 & in1).mean())
    out.update(coverage_pos=np.mean(cp), coverage_neg=np.mean(cn), uncertain=np.mean(un))
    return out


def main():
    S = eval_sets()
    yv = S["val"][2]
    zv = ens("ablation_experts", "val")
    cal = Calibrator(zv, yv, 0.1)
    pv = np.stack([cal.calibrated(zv[:, j], j) for j in range(yv.shape[1])], 1)
    # merged class on the validation fold
    ym_v = np.maximum(yv[:, J["AF"]], yv[:, J["AFL"]])
    pm_v = np.maximum(pv[:, J["AF"]], pv[:, J["AFL"]])
    s = np.where(ym_v == 1, 1 - pm_v, pm_v)
    qm = (conformal_quantile(s[ym_v == 0], 0.1), conformal_quantile(s[ym_v == 1], 0.1))

    prev = pd.DataFrame({k: S[k][2].mean(0) for k in EXTERNAL + ["ptbxl_test"]}, index=CLASSES)
    med = prev.median(1)
    prev.to_csv(ROOT / "results" / "mapping_prevalence.csv")
    rows = []
    for k in EXTERNAL:
        y = S[k][2].copy()
        z = ens("ablation_experts", k)
        p = np.stack([cal.calibrated(z[:, j], j) for j in range(y.shape[1])], 1)

        def cols_for(Y, exclude=(), extra=()):
            out = []
            for j in range(Y.shape[1]):
                if CLASSES[j] in exclude or not (30 <= Y[:, j].sum() < len(Y)):
                    continue
                out.append((Y[:, j], p[:, j], *cal.q_mondrian[j], z[:, j]))
            return out + list(extra)

        rows.append(dict(target=k, mapping="given", **score(cols_for(y))))
        if k == "ningbo":
            y2 = y.copy()
            y2[:, J["AF"]] = y[:, J["AFL"]]
            rows.append(dict(target=k, mapping="afl_as_af", **score(cols_for(y2, exclude=("AFL",)))))
        else:
            rows.append(dict(target=k, mapping="afl_as_af", **score(cols_for(y))))
        ym = np.maximum(y[:, J["AF"]], y[:, J["AFL"]])
        pm = np.maximum(p[:, J["AF"]], p[:, J["AFL"]])
        zm = np.maximum(z[:, J["AF"]], z[:, J["AFL"]])
        rows.append(dict(target=k, mapping="merged_af",
                         **score(cols_for(y, exclude=("AF", "AFL"), extra=[(ym, pm, *qm, zm)]))))
        rows.append(dict(target=k, mapping="drop_afl", **score(cols_for(y, exclude=("AFL",)))))
        sparse = tuple(c for c in CLASSES if med[c] > 0 and prev.at[c, k] < med[c] / 5)
        rows.append(dict(target=k, mapping="sparse_out", excluded=",".join(sparse),
                         **score(cols_for(y, exclude=sparse))))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "mapping_sensitivity.csv", index=False)
    with pd.option_context("display.width", 220):
        print(df.round(3).to_string())


if __name__ == "__main__":
    main()
