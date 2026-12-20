"""Common-class analysis: the macro averages of the paper cover 9 to 20 classes depending on the database.
Here every metric is recomputed over the classes that have at least 30 positives in ALL evaluated sets (PTB-XL test,
the five external databases and, with ECG_CONFIRMATION=1, SPH), so that the averages describe one task.
Arms: seed ensembles of fusion (ablation_experts), full model (cls_ml), ResNet1D, LightGBM, stacked LightGBM.
Calibration and Mondrian quantiles from the whole PTB-XL validation fold, as in evaluate.py.
Output: results/common_classes.csv
Usage: [ECG_CONFIRMATION=1] python common_classes.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import RESULTS, eval_sets
from evaluate import Calibrator, ece
from labels import CLASSES

ROOT = RESULTS.parents[1]
ARMS = ["ablation_experts", "cls_ml", "resnet1d", "lgbm", "stack_lgbm"]


def ens(arm, k):
    return np.mean([np.load(p / f"{k}_logit.npy") for p in sorted((RESULTS / arm).glob("seed*"))
                    if (p / f"{k}_logit.npy").exists()], 0)


def main():
    S = eval_sets()
    targets = [k for k in S if k not in ("val", "st_petersburg_incart")]
    common = [j for j in range(len(CLASSES)) if all(30 <= S[k][2][:, j].sum() < len(S[k][2]) for k in targets)]
    print("common classes:", [CLASSES[j] for j in common], flush=True)
    yv = S["val"][2]
    rows = []
    for arm in ARMS:
        cal = Calibrator(ens(arm, "val"), yv, 0.1)
        for k in targets:
            y, z = S[k][2], ens(arm, k)
            au, e, cp, un = [], [], [], []
            for j in common:
                p = cal.calibrated(z[:, j], j)
                q0, q1 = cal.q_mondrian[j]
                in0, in1 = p <= q0, (1 - p) <= q1
                au.append(roc_auc_score(y[:, j], z[:, j]))
                e.append(ece(y[:, j], p))
                cp.append(in1[y[:, j] == 1].mean())
                un.append((in0 & in1).mean())
            rows.append(dict(arm=arm, target=k, n_classes=len(common), auroc=np.mean(au), ece=np.mean(e),
                             coverage_pos=np.mean(cp), uncertain=np.mean(un)))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "common_classes.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.pivot_table(index="target", columns="arm", values="auroc").round(3))
        print(df[df.arm == "ablation_experts"].round(3).to_string())


if __name__ == "__main__":
    main()
