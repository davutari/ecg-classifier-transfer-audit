"""The four frozen tests on SPH (notes/confirmation_sph_frozen_2026-12-19.md, mapping amendment of the same day).

Primary model: three-expert fusion without neighbour components (arm ablation_experts), mean logit of the five seeds.
Calibration (Platt), F1 thresholds and Mondrian quantiles come from the PTB-XL validation fold (evaluate.Calibrator),
with the validation logits averaged over seeds as in evaluate.py. Classes with at least 30 SPH positives.
Intervals: patient-cluster bootstrap, 2000 replicates (the same replicate weights for every quantity), percentile 95%.
One-sided bootstrap p-values for the four tests, Holm-corrected as one family at 0.05.

  H1  share of NSR + SB in the summed class-wise ECE > 0.40
  H2  macro positive coverage of Mondrian sets at alpha 0.1 < 0.85
  H3  local Platt on 500 records drawn by patient lowers macro ECE on the held-out patients by > 30%
      (five seeds of the primary arm x five repetitions; replicate weights restricted to the held-out patients)
  H4  macro AUROC of the primary model > ResNet1D ensemble (paired)
Secondary: full model minus primary in macro AUROC; per-class table; record-level interval widths; SB labels at
50-60 bpm (heart rate from the handcrafted features).
Output: results/sph_confirmation.csv (tests), results/sph_confirmation_classes.csv, results/sph_confirmation.json
Usage: ECG_CONFIRMATION=1 python sph_confirm.py [--B 2000]
"""
import argparse
import json
import os

assert os.environ.get("ECG_CONFIRMATION") == "1", "set ECG_CONFIRMATION=1"

import numpy as np
import pandas as pd
from scipy.special import expit

from data import PROCESSED, RESULTS, eval_sets
from evaluate import Calibrator, platt
from labels import CLASSES

ROOT = RESULTS.parents[1]
ALPHA, MIN_POS, N_BINS = 0.1, 30, 15


def ens(arm, split):
    seeds = sorted(p for p in (RESULTS / arm).glob("seed*") if (p / f"{split}_logit.npy").exists())
    assert len(seeds) == 5, (arm, split, len(seeds))
    return np.mean([np.load(p / f"{split}_logit.npy") for p in seeds], 0)


def weighted_ece(y, p, W):
    """ECE (15 equal-width bins) under record weights W (B x N) -> (B,)."""
    idx = np.clip(np.digitize(np.clip(p, 1e-7, 1 - 1e-7), np.linspace(0, 1, N_BINS + 1)) - 1, 0, N_BINS - 1)
    gap = np.zeros((W.shape[0], N_BINS))
    for b in range(N_BINS):
        m = idx == b
        if m.any():
            gap[:, b] = np.abs(W[:, m] @ (y[m] - p[m]))
    return gap.sum(1) / W.sum(1)


def weighted_auroc(y, s, W):
    """AUROC under record weights W (B x N); ties counted one half."""
    o = np.argsort(s, kind="mergesort")
    ys, ss, Wo = y[o], s[o], W[:, o]
    _, start, counts = np.unique(ss, return_index=True, return_counts=True)
    neg = Wo * (ys == 0)
    pos = Wo * (ys == 1)
    grp = np.repeat(np.arange(len(start)), counts)  # tie group of every sorted record
    gneg = np.add.reduceat(neg, start, axis=1)  # negative weight per tie group
    below = np.cumsum(gneg, 1) - gneg  # negative weight in the groups strictly below; ties count one half
    num = (pos * (below[:, grp] + 0.5 * gneg[:, grp])).sum(1)
    return num / (pos.sum(1) * neg.sum(1))


def bootstrap_weights(patients, B, rng):
    """(B x N) record weights: each replicate draws patients with replacement; a record gets its patient's count."""
    codes, inv = np.unique(patients, return_inverse=True)
    W = np.empty((B, len(patients)), np.float32)
    for b in range(B):
        c = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes)).astype(np.float32)
        W[b] = c[inv]
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sets = eval_sets()
    _, meta, Y = sets["sph"]
    yv = sets["val"][2]
    valid = [j for j in range(Y.shape[1]) if MIN_POS <= Y[:, j].sum() < len(Y)]
    names = [CLASSES[j] for j in valid]
    print("classes:", len(valid), names, flush=True)
    patients = meta["patient"].to_numpy()
    W = bootstrap_weights(patients, a.B, rng)
    W1 = np.ones((1, len(patients)), np.float32)
    Wrec = np.stack([np.bincount(rng.integers(0, len(patients), len(patients)), minlength=len(patients))
                     for _ in range(a.B)]).astype(np.float32)  # record-level replicates, for comparison only

    arms = {"primary": "ablation_experts", "resnet": "resnet1d", "full": "cls_ml", "stack": "stack_lgbm",
            "lgbm": "lgbm"}
    Z, P, cal = {}, {}, {}
    for k, arm in arms.items():
        cal[k] = Calibrator(ens(arm, "val"), yv, ALPHA)
        Z[k] = ens(arm, "sph")
        P[k] = np.stack([cal[k].calibrated(Z[k][:, j], j) for j in range(Y.shape[1])], 1)

    out, cls_rows = {}, []
    # per-class quantities of the primary model
    E = {j: weighted_ece(Y[:, j], P["primary"][:, j], W) for j in valid}
    E0 = {j: float(weighted_ece(Y[:, j], P["primary"][:, j], W1)[0]) for j in valid}
    Erec = {j: weighted_ece(Y[:, j], P["primary"][:, j], Wrec) for j in valid}

    # H1
    i_nsr, i_sb = CLASSES.index("NSR"), CLASSES.index("SB")
    tot = sum(E.values())
    share = (E[i_nsr] + E[i_sb]) / tot
    share0 = (E0[i_nsr] + E0[i_sb]) / sum(E0.values())
    share_rec = (Erec[i_nsr] + Erec[i_sb]) / sum(Erec.values())
    out["H1"] = dict(estimate=share0, lo=np.percentile(share, 2.5), hi=np.percentile(share, 97.5),
                     p=float((share <= 0.40).mean()), threshold=0.40, direction="greater",
                     record_lo=np.percentile(share_rec, 2.5), record_hi=np.percentile(share_rec, 97.5))
    sb_only = E[i_sb] / sum(E[j] for j in valid if j != i_nsr)
    out["H1_sensitivity_sb_without_nsr"] = dict(estimate=float(E0[i_sb] / sum(E0[j] for j in valid if j != i_nsr)),
                                                lo=np.percentile(sb_only, 2.5), hi=np.percentile(sb_only, 97.5))

    # H2
    cov, cov_neg, unc, emp = [], [], [], []
    cov0 = []
    for j in valid:
        q0, q1 = cal["primary"].q_mondrian[j]
        p, y = P["primary"][:, j], Y[:, j]
        in0, in1 = p <= q0, (1 - p) <= q1
        pos, negm = y == 1, y == 0
        cov.append((W[:, pos] @ in1[pos]) / W[:, pos].sum(1))
        cov_neg.append((W[:, negm] @ in0[negm]) / W[:, negm].sum(1))
        unc.append((W @ (in0 & in1)) / W.sum(1))
        emp.append((W @ (~in0 & ~in1)) / W.sum(1))
        cov0.append(in1[pos].mean())
        cls_rows.append(dict(cls=CLASSES[j], n_pos=int(y.sum()), prevalence=float(y.mean()), ece=E0[j],
                             coverage_pos=float(in1[pos].mean()), coverage_neg=float(in0[negm].mean()),
                             uncertain=float((in0 & in1).mean()), empty=float((~in0 & ~in1).mean()),
                             q0=q0, q1=q1))
    cov = np.mean(cov, 0)
    out["H2"] = dict(estimate=float(np.mean(cov0)), lo=np.percentile(cov, 2.5), hi=np.percentile(cov, 97.5),
                     p=float((cov >= 0.85).mean()), threshold=0.85, direction="less",
                     coverage_neg=float(np.mean([r["coverage_neg"] for r in cls_rows])),
                     uncertain=float(np.mean([r["uncertain"] for r in cls_rows])),
                     empty=float(np.mean([r["empty"] for r in cls_rows])),
                     uncertain_lo=np.percentile(np.mean(unc, 0), 2.5), uncertain_hi=np.percentile(np.mean(unc, 0), 97.5))

    # H3: local Platt, 500 records drawn by patient, five seeds x five repetitions
    codes, inv = np.unique(patients, return_inverse=True)
    seeds = sorted(p for p in (RESULTS / "ablation_experts").glob("seed*") if (p / "sph_logit.npy").exists())
    red_b, red0 = [], []
    for s_dir in seeds:
        zs = np.load(s_dir / "sph_logit.npy")
        cs = Calibrator(np.load(s_dir / "val_logit.npy"), yv, ALPHA)
        Ps = np.stack([cs.calibrated(zs[:, j], j) for j in valid], 1)
        for rep in range(5):
            r = np.random.default_rng([a.seed, int(s_dir.name[4:]), rep])
            order = r.permutation(len(codes))
            counts = np.bincount(inv, minlength=len(codes))[order]
            take = order[:int(np.searchsorted(np.cumsum(counts), 500)) + 1]
            local = np.isin(inv, take)
            held = ~local
            Pl = Ps.copy()
            for i, j in enumerate(valid):
                yl = Y[local, j]
                if 5 <= yl.sum() <= local.sum() - 5:
                    a_, b_ = platt(zs[local, j], yl)
                    Pl[:, i] = expit(a_ * zs[:, j] + b_)
            Wh = W[:, held]
            e_none = np.mean([weighted_ece(Y[held, j], Ps[held, i], Wh) for i, j in enumerate(valid)], 0)
            e_pl = np.mean([weighted_ece(Y[held, j], Pl[held, i], Wh) for i, j in enumerate(valid)], 0)
            red_b.append(1 - e_pl / e_none)
            e0n = np.mean([weighted_ece(Y[held, j], Ps[held, i], W1[:, held]) for i, j in enumerate(valid)])
            e0p = np.mean([weighted_ece(Y[held, j], Pl[held, i], W1[:, held]) for i, j in enumerate(valid)])
            red0.append(dict(seed=s_dir.name, rep=rep, n_local=int(local.sum()), ece_none=e0n, ece_platt=e0p,
                             reduction=1 - e0p / e0n))
            print(f"H3 {s_dir.name} rep {rep}: n={local.sum()} ECE {e0n:.4f} -> {e0p:.4f}", flush=True)
    red = np.mean(red_b, 0)
    out["H3"] = dict(estimate=float(np.mean([d["reduction"] for d in red0])), lo=np.percentile(red, 2.5),
                     hi=np.percentile(red, 97.5), p=float((red <= 0.30).mean()), threshold=0.30, direction="greater",
                     runs=len(red0))

    # H4 and secondary AUROC comparisons
    def macro_auc(k, Wm):
        return np.mean([weighted_auroc(Y[:, j], Z[k][:, j], Wm) for j in valid], 0)
    au = {k: macro_auc(k, W) for k in arms}
    au0 = {k: float(macro_auc(k, W1)[0]) for k in arms}
    d = au["primary"] - au["resnet"]
    out["H4"] = dict(estimate=au0["primary"] - au0["resnet"], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                     p=float((d <= 0).mean()), threshold=0.0, direction="greater",
                     auroc_primary=au0["primary"], auroc_resnet=au0["resnet"])
    for k in ("full", "stack", "lgbm"):
        dk = au[k] - au["primary"]
        out[f"secondary_{k}_minus_primary_auroc"] = dict(estimate=au0[k] - au0["primary"], lo=np.percentile(dk, 2.5),
                                                       hi=np.percentile(dk, 97.5), auroc=au0[k])
    for i, j in enumerate(valid):
        cls_rows[i]["auroc_primary"] = float(weighted_auroc(Y[:, j], Z["primary"][:, j], W1)[0])
        cls_rows[i]["auroc_resnet"] = float(weighted_auroc(Y[:, j], Z["resnet"][:, j], W1)[0])

    # Holm over the four tests
    tests = ["H1", "H2", "H3", "H4"]
    order = sorted(tests, key=lambda t: out[t]["p"])
    running = 0.0
    for r, t in enumerate(order):
        running = max(running, min(1.0, (len(tests) - r) * out[t]["p"]))
        out[t]["p_holm"] = running
        out[t]["confirmed"] = bool(running < 0.05 and (out[t]["lo"] > out[t]["threshold"] if out[t]["direction"] ==
                                                        "greater" else out[t]["hi"] < out[t]["threshold"]))

    # descriptive: SB labels by heart rate band
    hr = pd.read_parquet(PROCESSED / "sph_features.parquet").set_index("record").loc[meta["record"], "hr"].to_numpy()
    sb, nsr = Y[:, i_sb] == 1, Y[:, i_nsr] == 1
    bands = {"<50": hr < 50, "50-60": (hr >= 50) & (hr < 60), "60-100": (hr >= 60) & (hr <= 100), ">100": hr > 100}
    out["descriptive_hr"] = {b: dict(n=int(m.sum()), sb=float(sb[m].mean()) if m.any() else None,
                                     nsr=float(nsr[m].mean()) if m.any() else None) for b, m in bands.items()}
    out["n_records"], out["n_patients"], out["classes"] = len(meta), int(len(np.unique(patients))), names
    out["B"], out["bootstrap_seed"] = a.B, a.seed

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    (ROOT / "results" / "sph_confirmation.json").write_text(json.dumps(clean(out), indent=1))
    pd.DataFrame([dict(test=t, **{k: clean(v) for k, v in out[t].items()}) for t in tests]).to_csv(
        ROOT / "results" / "sph_confirmation.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(ROOT / "results" / "sph_confirmation_classes.csv", index=False)
    pd.DataFrame(red0).to_csv(ROOT / "results" / "sph_confirmation_h3_runs.csv", index=False)
    for t in tests:
        o = out[t]
        print(f"{t}: {o['estimate']:.4f} [{o['lo']:.4f}, {o['hi']:.4f}] p={o['p']:.4f} Holm={o['p_holm']:.4f} "
              f"confirmed={o['confirmed']}", flush=True)


if __name__ == "__main__":
    main()
