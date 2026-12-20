"""Standard performance metrics for multi-label ECG classification.

Per class (binary, threshold chosen on the validation fold):
  AUROC, AUPRC, sensitivity (recall, TPR), specificity (TNR), PPV (precision), NPV,
  accuracy, balanced accuracy, F1, F2, MCC, Cohen's kappa, Youden's J, LR+, LR-
Calibration: ECE (15 equal-width bins), MCE, Brier score, log-loss (NLL)
Multi-label (record level): macro/micro/weighted F1, macro/micro AUROC and AUPRC, Hamming loss, subset accuracy
  (exact match), sample-based F1 and Jaccard, label-ranking average precision, coverage error, ranking loss
"""
import numpy as np
from sklearn.metrics import (average_precision_score, coverage_error, label_ranking_average_precision_score,
                             label_ranking_loss, roc_auc_score)


def _div(a, b):
    return float(a / b) if b > 0 else np.nan


def binary(y, p, threshold):
    """y in {0,1}, p: probability, threshold: decision threshold."""
    t = p >= threshold
    tp = float(np.sum(t & (y == 1)))
    tn = float(np.sum(~t & (y == 0)))
    fp = float(np.sum(t & (y == 0)))
    fn = float(np.sum(~t & (y == 1)))
    n = tp + tn + fp + fn
    se, sp = _div(tp, tp + fn), _div(tn, tn + fp)
    ppv, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    return dict(sensitivity=se, specificity=sp, ppv=ppv, npv=npv, accuracy=po,
                balanced_accuracy=np.nanmean([se, sp]), f1=_div(2 * tp, 2 * tp + fp + fn),
                f2=_div(5 * tp, 5 * tp + 4 * fn + fp),
                mcc=_div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
                kappa=_div(po - pe, 1 - pe),
                youden=se + sp - 1 if not (np.isnan(se) or np.isnan(sp)) else np.nan,
                lr_plus=_div(se, 1 - sp) if not np.isnan(sp) else np.nan,
                lr_minus=_div(1 - se, sp) if not np.isnan(se) else np.nan,
                tp=tp, fp=fp, tn=tn, fn=fn)


def calibration(y, p, n_bins=15):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    ece, mce = 0.0, 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            gap = abs(y[m].mean() - p[m].mean())
            ece += m.mean() * gap
            mce = max(mce, gap)
    return dict(ece=ece, mce=mce, brier=float(np.mean((p - y) ** 2)),
                nll=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))


def ranking(y, s):
    both = 0 < y.sum() < len(y)
    return dict(auroc=roc_auc_score(y, s) if both else np.nan,
                auprc=average_precision_score(y, s) if y.sum() > 0 else np.nan)


def multilabel(Y, P, thresholds, min_pos=1):
    """Record-level multi-label metrics. Y, P: (N, C). Classes are filtered by min_pos."""
    sel = [j for j in range(Y.shape[1]) if min_pos <= Y[:, j].sum() < len(Y)]
    if not sel:
        return dict(n_classes=0)
    Y, P = Y[:, sel], P[:, sel]
    T = P >= np.asarray(thresholds)[sel]
    tp = (T & (Y == 1)).sum(0).astype(float)
    fp = (T & (Y == 0)).sum(0).astype(float)
    fn = (~T & (Y == 1)).sum(0).astype(float)
    f1_c = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    support = Y.sum(0)
    inter = (T & (Y == 1)).sum(1)
    union = (T | (Y == 1)).sum(1)
    sample_f1 = np.where(T.sum(1) + Y.sum(1) > 0, 2 * inter / np.maximum(T.sum(1) + Y.sum(1), 1), 1.0)
    labelled = (Y.sum(1) > 0) & (len(sel) >= 2)  # ranking metrics need at least two classes
    return dict(
        n_classes=len(sel),
        macro_f1=float(np.nanmean(f1_c)),
        micro_f1=_div(2 * tp.sum(), 2 * tp.sum() + fp.sum() + fn.sum()),
        weighted_f1=float(np.nansum(f1_c * support) / support.sum()),
        macro_auroc=float(np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in range(Y.shape[1])])),
        micro_auroc=float(roc_auc_score(Y.ravel(), P.ravel())),
        macro_auprc=float(np.mean([average_precision_score(Y[:, j], P[:, j]) for j in range(Y.shape[1])])),
        micro_auprc=float(average_precision_score(Y.ravel(), P.ravel())),
        hamming_loss=float((T != (Y == 1)).mean()),
        subset_accuracy=float((T == (Y == 1)).all(1).mean()),
        sample_f1=float(sample_f1.mean()),
        sample_jaccard=float(np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean()),
        lrap=float(label_ranking_average_precision_score(Y[labelled], P[labelled])) if labelled.any() else np.nan,
        coverage_error=float(coverage_error(Y[labelled], P[labelled])) if labelled.any() else np.nan,
        ranking_loss=float(label_ranking_loss(Y[labelled], P[labelled])) if labelled.any() else np.nan,
    )


def bootstrap_ci(fn, n, B=1000, seed=0, groups=None):
    """fn(idx) -> scalar. Record-level resampling (patient-level if groups is given); 95% percentile CI."""
    rng = np.random.default_rng(seed)
    if groups is not None:
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = []
    for _ in range(B):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        try:
            vals.append(fn(idx))
        except ValueError:
            continue
    vals = np.asarray(vals, float)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
