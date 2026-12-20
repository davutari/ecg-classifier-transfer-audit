"""Outputs of the stored PTB-XL models on the SPH confirmation set (notes/confirmation_sph_frozen_2026-12-19.md).

Nothing is trained on SPH and no output of the other databases is overwritten: only files named sph_* are written.
  resnet1d, kan       stored weights (model.pt), applied to SPH
  lgbm, stack_lgbm    the boosters were not stored; they are refitted with the seed and settings of the stored run on
                      the PTB-XL training split (early stopping on the validation fold), exactly as before
  iforest             refitted the same way (random_state 0); mahalanobis is deterministic
  memory, cls_ml,     meta-models refitted on the PTB-XL validation fold exactly as in cls_ml.py
  ablation_experts
Every refitted or reloaded model is checked: its outputs on the PTB-XL internal test fold (and on the validation fold
where the arm stores raw outputs there) must reproduce the stored outputs. The check is written to
results/sph_reproduction_check.csv; an arm that does not reproduce is reported and its SPH output is still written,
so that the size of the difference can be judged.
Usage: ECG_CONFIRMATION=1 python sph_predict.py [--workers 6] [--arms ...]
"""
import argparse
import os

assert os.environ.get("ECG_CONFIRMATION") == "1", "set ECG_CONFIRMATION=1"

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold  # noqa: F401  (kept for parity with cls_ml.py)
from sklearn.preprocessing import StandardScaler

import train_resnet
from cls_ml import COMPONENTS, logit, memory_predict, meta_inputs, normalize
from data import RESULTS, eval_sets, ptbxl_splits
from train_classic import Scaler, feature_matrices, train_lgbm
from train_kan import KAN
from train_resnet import WIDTHS, ResNet1D, predict

ROOT = RESULTS.parents[1]
CHECK = ["ptbxl_test"]
rows = []


def check(arm, seed, split, new):
    f = RESULTS / arm / seed / f"{split}_logit.npy"
    if not f.exists():
        f = RESULTS / arm / f"{split}_score.npy"
    old = np.load(f).astype(np.float64)
    d = np.abs(new.astype(np.float64) - old)
    rows.append(dict(arm=arm, seed=seed, split=split, max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                     corr=float(np.corrcoef(new.ravel(), old.ravel())[0, 1])))
    print(f"check {arm} {seed} {split}: max |diff| {d.max():.2e}", flush=True)


def seeds(arm):
    return sorted(p.name for p in (RESULTS / arm).glob("seed*") if (p / "val_logit.npy").exists())


def resnet(sets, workers):
    torch.set_num_threads(workers)
    train_resnet.NORM = "none"
    n = sets["val"][2].shape[1]
    for s in seeds("resnet1d"):
        d = RESULTS / "resnet1d" / s
        m = ResNet1D(n, WIDTHS["small"])
        m.load_state_dict(torch.load(d / "model.pt"))
        z, _ = predict(m, sets["ptbxl_test"][0], emb=True)
        check("resnet1d", s, "ptbxl_test", z)
        z, g = predict(m, sets["sph"][0], emb=True)
        np.save(d / "sph_logit.npy", z)
        np.save(d / "sph_emb.npy", g)


def kan(D):
    sc = Scaler().fit(D["train"][0])
    for s in seeds("kan"):
        d = RESULTS / "kan" / s
        m = KAN([D["train"][0].shape[1], 64, D["train"][1].shape[1]], 5)
        m.load_state_dict(torch.load(d / "model.pt"))
        m.eval()
        with torch.no_grad():
            for k in CHECK + ["sph"]:
                z = m(torch.from_numpy(sc.transform(D[k][0]))).numpy()
                check("kan", s, k, z) if k != "sph" else np.save(d / "sph_logit.npy", z)


def lgbm(D, workers, arm="lgbm"):
    for s in seeds(arm):
        Dk = {k: D[k] for k in ["train", "val"] + CHECK + ["sph"]}
        if arm == "stack_lgbm":
            src = RESULTS / "resnet1d" / s
            Dk = {k: (np.concatenate([F, np.load(src / f"{k}_emb.npy").astype(np.float32)], 1), y)
                  for k, (F, y) in Dk.items()}
        z = train_lgbm(Dk, int(s.replace("seed", "")), workers)
        for k in CHECK + ["val"]:
            check(arm, s, k, z[k])
        np.save(RESULTS / arm / s / "sph_logit.npy", z["sph"])


def anomaly(D, workers):
    sc = Scaler().fit(D["train"][0])
    m = IsolationForest(n_estimators=500, random_state=0, n_jobs=workers).fit(sc.transform(D["train"][0]))
    for k in CHECK + ["sph"]:
        sc_k = -m.score_samples(sc.transform(D[k][0]))
        check("anomaly/iforest", "", k, sc_k) if k != "sph" else np.save(
            RESULTS / "anomaly" / "iforest" / "sph_score.npy", sc_k.astype(np.float32))
    d = RESULTS / "resnet1d" / "seed0"
    G = np.load(d / "train_emb.npy").astype(np.float64)
    from sklearn.covariance import LedoitWolf
    mu = G.mean(0)
    P = LedoitWolf().fit(G - mu).precision_
    for k in CHECK + ["sph"]:
        H = np.load(d / f"{k}_emb.npy").astype(np.float64) - mu
        sc_k = np.einsum("ij,jk,ik->i", H, P, H)
        check("anomaly/mahalanobis", "", k, sc_k) if k != "sph" else np.save(
            RESULTS / "anomaly" / "mahalanobis" / "sph_score.npy", sc_k.astype(np.float32))


def meta(sets, arm, experts, components, k_mem=50, C=0.1):
    """cls_ml.py for the splits val (fit), ptbxl_test (check) and sph (write)."""
    ytr = ptbxl_splits()["train"][2]
    yv = sets["val"][2]
    for s in seeds(arm):
        ed = RESULTS / "resnet1d" / s
        Gm = normalize(np.load(ed / "train_emb.npy"))
        inputs = {}
        for split in ["val"] + CHECK + ["sph"]:
            Pm, fam = memory_predict(Gm, ytr, normalize(np.load(ed / f"{split}_emb.npy")), k_mem)
            ex = [np.load(RESULTS / e / s / f"{split}_logit.npy") for e in experts]
            nov = [np.load(RESULTS / "anomaly" / m / f"{split}_score.npy") for m in ("iforest", "mahalanobis")]
            inputs[split] = (ex, logit(Pm), fam, nov)
        if arm == "cls_ml":
            md = RESULTS / "memory" / s
            check("memory", s, "ptbxl_test", inputs["ptbxl_test"][1])
            np.save(md / "sph_logit.npy", inputs["sph"][1])
            np.save(md / "sph_familiarity.npy", inputs["sph"][2])
        out = {k: np.zeros((len(v[1]), yv.shape[1]), np.float32) for k, v in inputs.items() if k != "val"}
        for j in range(yv.shape[1]):
            if yv[:, j].sum() < 10:
                for k in out:
                    out[k][:, j] = inputs[k][0][0][:, j]
                continue
            Xv = meta_inputs(*inputs["val"], j, components)
            sc = StandardScaler().fit(Xv)
            m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xv), yv[:, j])
            for k in out:
                out[k][:, j] = m.decision_function(sc.transform(meta_inputs(*inputs[k], j, components)))
        for k in CHECK:
            check(arm, s, k, out[k])
        np.save(RESULTS / arm / s / "sph_logit.npy", out["sph"])
        if arm == "cls_ml":
            np.save(RESULTS / arm / s / "sph_emb.npy", np.load(ed / "sph_emb.npy"))


def ensembles(arms):
    for arm in arms:
        ss = seeds(arm)
        out = RESULTS / f"{arm}_ensemble" / "seed0"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "sph_logit.npy", np.mean([np.load(RESULTS / arm / s / "sph_logit.npy") for s in ss], 0))
        print(f"{arm}_ensemble: sph from {len(ss)} seeds", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arms", nargs="+",
                    default=["resnet1d", "kan", "lgbm", "stack_lgbm", "anomaly", "cls_ml", "ablation_experts",
                             "ensembles"])
    a = ap.parse_args()
    sets = eval_sets()
    print("sph records:", len(sets["sph"][1]), flush=True)
    D = None
    for arm in a.arms:
        if arm in ("kan", "lgbm", "stack_lgbm", "anomaly") and D is None:
            D, _ = feature_matrices()
        if arm == "resnet1d":
            resnet(sets, a.workers)
        elif arm == "kan":
            kan(D)
        elif arm in ("lgbm", "stack_lgbm"):
            lgbm(D, a.workers, arm)
        elif arm == "anomaly":
            anomaly(D, a.workers)
        elif arm == "cls_ml":
            meta(sets, "cls_ml", ["resnet1d", "lgbm", "kan"], COMPONENTS)
        elif arm == "ablation_experts":
            meta(sets, "ablation_experts", ["resnet1d", "lgbm", "kan"], [])
        elif arm == "ensembles":
            ensembles(["resnet1d", "lgbm", "kan", "stack_lgbm", "cls_ml", "ablation_experts"])
        f = ROOT / "results" / "sph_reproduction_check.csv"
        old = pd.read_csv(f) if f.exists() else None
        df = pd.DataFrame(rows)
        (pd.concat([old, df]).drop_duplicates(["arm", "seed", "split"], keep="last") if old is not None else df).to_csv(
            f, index=False)


if __name__ == "__main__":
    main()
