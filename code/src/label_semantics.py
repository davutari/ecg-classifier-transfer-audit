"""Audit of label conventions: sinus rhythm (NSR), sinus bradycardia (SB) and the atrial flutter code (AFL).

Model-free part: how often a record that is in the normal rate range (60-100 bpm, measured from lead II) and carries
no non-sinus rhythm label (AF, AFL, pacing) is labelled NSR in each database; the same for sinus bradycardia below
60 bpm and sinus tachycardia above 100 bpm; and how many of the six rhythm labels a record carries. Differences
between databases are differences in labelling convention.
Model part (seed ensemble, Platt-calibrated on the PTB-XL validation fold): calibration and discrimination of the
NSR and SB outputs, what the records with a confident NSR prediction but no NSR label are labelled as, how many
records with the SB label receive a low SB probability, and class-macro ECE and AUROC with and without these classes.
Flutter part (single models, mean over the seeds): in Ningbo no record carries the code of atrial fibrillation and
22% carry the code of atrial flutter (the source study merged the two rhythms). The AUROC of the flutter label is
computed for the flutter output and for the fibrillation output, and the class-macro AUROC with the flutter label
scored by the fibrillation output.

Usage: python label_semantics.py [--arm cls_ml_ensemble]
Output: results/label_semantics.csv, results/label_semantics_flutter.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import PTBXL_SPLITS, RESULTS, ROOT, eval_sets, ptbxl_splits
from evaluate import Calibrator, ece
from labels import CLASSES
from train_classic import feature_table

SPLITS = ["ptbxl_test", "chapman_shaoxing", "ningbo", "georgia", "cpsc_2018", "cpsc_2018_extra"]
J = {c: i for i, c in enumerate(CLASSES)}
RHYTHM = ["NSR", "SB", "STach", "SA", "AF", "AFL"]
FLUTTER_ARMS = ["resnet1d", "cls_ml"]
SEEDS = range(5)


def heart_rate(split, meta):
    k = "ptbxl" if split in PTBXL_SPLITS else split
    return feature_table(k).loc[meta["record"].values, "hr"].to_numpy(float)


def rate(mask, label):
    return float(label[mask].mean()) if mask.any() else np.nan


def conventions(y, hr):
    non_sinus = (y[:, [J["AF"], J["AFL"], J["PR"]]].sum(1) > 0)
    sinus = ~non_sinus & np.isfinite(hr)
    normal, brady, tachy = sinus & (hr >= 60) & (hr <= 100), sinus & (hr < 60), sinus & (hr > 100)
    slow, border = sinus & (hr < 50), sinus & (hr >= 50) & (hr < 60)  # the two conventions differ in this band
    k = y[:, [J[c] for c in RHYTHM]].sum(1)  # number of rhythm labels of a record
    return dict(n=len(y), nsr_prevalence=float(y[:, J["NSR"]].mean()), sb_prevalence=float(y[:, J["SB"]].mean()),
                af_prevalence=float(y[:, J["AF"]].mean()), afl_prevalence=float(y[:, J["AFL"]].mean()),
                one_rhythm_label=float((k == 1).mean()), several_rhythm_labels=float((k > 1).mean()),
                n_normal_rate=int(normal.sum()), nsr_given_normal_rate=rate(normal, y[:, J["NSR"]]),
                n_below_60=int(brady.sum()), sb_given_below_60=rate(brady, y[:, J["SB"]]),
                nsr_given_below_60=rate(brady, y[:, J["NSR"]]),
                n_below_50=int(slow.sum()), sb_given_below_50=rate(slow, y[:, J["SB"]]),
                nsr_given_below_50=rate(slow, y[:, J["NSR"]]),
                n_50_60=int(border.sum()), sb_given_50_60=rate(border, y[:, J["SB"]]),
                nsr_given_50_60=rate(border, y[:, J["NSR"]]),
                n_above_100=int(tachy.sum()), stach_given_above_100=rate(tachy, y[:, J["STach"]]),
                nsr_given_above_100=rate(tachy, y[:, J["NSR"]]))


def flutter(sets, min_pos):
    """AUROC of the flutter label under the flutter and the fibrillation output; mean over the seeds."""
    af, afl = J["AF"], J["AFL"]
    rows = []
    for arm in FLUTTER_ARMS:
        for split in SPLITS:
            y = sets[split][2]
            valid = [j for j in range(y.shape[1]) if min_pos <= y[:, j].sum() < len(y)]
            if afl not in valid:
                continue
            per_seed = []
            for seed in SEEDS:
                z = np.load(RESULTS / arm / f"seed{seed}" / f"{split}_logit.npy")
                auc = {j: roc_auc_score(y[:, j], z[:, j]) for j in valid}
                by_af = roc_auc_score(y[:, afl], z[:, af])
                rescored = {**auc, afl: by_af}
                per_seed.append(dict(
                    auroc_afl_by_afl=auc[afl], auroc_afl_by_af=by_af, auroc_af_by_af=auc.get(af, np.nan),
                    macro_auroc=float(np.mean(list(auc.values()))),
                    macro_auroc_afl_by_af=float(np.mean(list(rescored.values())))))
            m = pd.DataFrame(per_seed).mean()
            rows.append(dict(arm=arm, split=split, n=len(y), n_af=int(y[:, af].sum()), n_afl=int(y[:, afl].sum()),
                             n_classes=len(valid), **m.to_dict()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="cls_ml_ensemble")
    ap.add_argument("--min_pos", type=int, default=30)
    a = ap.parse_args()
    sets = eval_sets()
    d = RESULTS / a.arm / "seed0"
    cal = Calibrator(np.load(d / "val_logit.npy"), sets["val"][2], 0.1)
    nsr, sb = J["NSR"], J["SB"]
    rows = []

    full = ptbxl_splits()  # model-free conventions on the whole of PTB-XL
    y_all = np.vstack([full[k][2] for k in PTBXL_SPLITS])
    hr_all = np.concatenate([heart_rate(k, full[k][1]) for k in PTBXL_SPLITS])
    rows.append(dict(split="ptbxl_all", **conventions(y_all, hr_all)))

    for split in SPLITS:
        _, meta, y = sets[split]
        z = np.load(d / f"{split}_logit.npy")
        hr = heart_rate(split, meta)
        r = dict(split=split, **conventions(y, hr))
        valid = [j for j in range(y.shape[1]) if a.min_pos <= y[:, j].sum() < len(y)]
        P = {j: cal.calibrated(z[:, j], j) for j in valid}
        e = {j: ece(y[:, j], P[j]) for j in valid}
        auc = {j: roc_auc_score(y[:, j], z[:, j]) for j in valid}
        rest = [j for j in valid if j != nsr]
        rest2 = [j for j in valid if j not in (nsr, sb)]
        r.update(n_classes=len(valid), macro_ece=float(np.mean(list(e.values()))),
                 macro_ece_without_nsr=float(np.mean([e[j] for j in rest])),
                 macro_ece_without_nsr_sb=float(np.mean([e[j] for j in rest2])),
                 macro_auroc=float(np.mean(list(auc.values()))),
                 macro_auroc_without_nsr=float(np.mean([auc[j] for j in rest])))
        if sb in valid:
            p, ys = P[sb], y[:, sb]
            r.update(sb_mean_p=float(p.mean()), sb_ece=e[sb], sb_auroc=auc[sb],
                     sb_missed_rate=float((p[ys == 1] < 0.5).mean()),
                     sb_hr_median=float(np.nanmedian(hr[ys == 1])))
        if nsr in valid:
            p, yn = P[nsr], y[:, nsr]
            fp = (p >= 0.5) & (yn == 0)
            others = np.delete(y, nsr, axis=1)
            r.update(nsr_mean_p=float(p.mean()), nsr_ece=e[nsr], nsr_auroc=auc[nsr],
                     nsr_fp_rate=float(fp[yn == 0].mean()), n_fp=int(fp.sum()),
                     fp_hr_median=float(np.nanmedian(hr[fp])) if fp.any() else np.nan)
            for c in ["SB", "STach", "SA", "AF", "AFL"]:
                r[f"fp_with_{c}"] = rate(fp, y[:, J[c]])
            r["fp_with_no_label"] = rate(fp, (others.sum(1) == 0).astype(float))
            rhythm = y[:, [J[c] for c in ["SB", "STach", "SA", "AF", "AFL", "PR"]]].sum(1) > 0
            r["fp_with_morphology_label_only"] = rate(fp, ((others.sum(1) > 0) & ~rhythm).astype(float))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "label_semantics.csv", index=False)
    fl = flutter(sets, a.min_pos)
    fl.to_csv(ROOT / "results" / "label_semantics_flutter.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 60):
        print(df.set_index("split").T.round(3))
        print(fl.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
