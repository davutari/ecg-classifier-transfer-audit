"""Sensitivity of the intervals to record dependence.

The external Challenge databases have no patient identifiers (Chapman-Shaoxing has one record per patient by its
description). Embedding similarity does not recover patients: on SPH, where identifiers exist, the nearest neighbour
of a record of a repeat patient is the same patient in 23% of cases. So patients cannot be reconstructed.
Instead the intervals are recomputed with pessimistic pseudo-patients: within strata of sex and 5-year age band,
records are joined in order of decreasing embedding cosine similarity (ResNet1D seed 0, union-find) into clusters of
at most m records. Such clusters hold the most alike records together, so a cluster bootstrap over them is expected to
widen the intervals at least as much as real repeat records would. The check on SPH and on the PTB-XL test fold, where
patients are known, shows whether that expectation holds.

Quantities (fusion = ablation_experts seed ensemble; calibration and Mondrian quantiles from the whole validation fold,
as in evaluate.py): macro AUROC, macro AUROC difference fusion - ResNet1D, macro ECE, macro positive
coverage of Mondrian sets at alpha 0.1. Bootstrap B = 1000, percentile 95%.
Output: results/cluster_sensitivity.csv
Usage: [ECG_CONFIRMATION=1] python cluster_sensitivity.py [--B 1000]
"""
import argparse

import numpy as np
import pandas as pd

from cls_ml import normalize
from data import RESULTS, eval_sets
from evaluate import Calibrator
from sph_confirm import bootstrap_weights, weighted_auroc, weighted_ece

ROOT = RESULTS.parents[1]


def ens(arm, k):
    seeds = sorted(p for p in (RESULTS / arm).glob("seed*") if (p / f"{k}_logit.npy").exists())
    return np.mean([np.load(p / f"{k}_logit.npy") for p in seeds], 0)


def similarity_clusters(G, meta, m, block=4096):
    """Union-find over within-stratum pairs in decreasing cosine similarity, cluster size capped at m."""
    n = len(G)
    age = pd.to_numeric(meta["age"], errors="coerce").to_numpy()
    band = np.where(np.isnan(age), -1, age // 5).astype(int)
    sex = meta["sex"].fillna("?").astype(str).to_numpy()
    strata = pd.Series(list(zip(sex, band))).astype(str).to_numpy()
    edges = []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        if len(idx) < 2:
            continue
        Gs = G[idx]
        kk = min(4, len(idx) - 1)
        for i in range(0, len(idx), block):
            S = Gs[i:i + block] @ Gs.T
            for r in range(S.shape[0]):
                S[r, i + r] = -2
            nb = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            sim = np.take_along_axis(S, nb, 1)
            for r in range(S.shape[0]):
                for c in range(kk):
                    edges.append((sim[r, c], idx[i + r], idx[nb[r, c]]))
    edges.sort(key=lambda e: -e[0])
    parent, size = np.arange(n), np.ones(n, int)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for _, a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb and size[ra] + size[rb] <= m:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]
    return np.array([find(i) for i in range(n)])


def quantities(Y, Zf, Zr, Pf, cal, valid, W):
    auf = np.mean([weighted_auroc(Y[:, j], Zf[:, j], W) for j in valid], 0)
    aur = np.mean([weighted_auroc(Y[:, j], Zr[:, j], W) for j in valid], 0)
    e = np.mean([weighted_ece(Y[:, j], Pf[:, j], W) for j in valid], 0)
    cov = []
    for j in valid:
        q0, q1 = cal.q_mondrian[j]
        pos = Y[:, j] == 1
        in1 = (1 - Pf[:, j]) <= q1
        cov.append((W[:, pos] @ in1[pos]) / W[:, pos].sum(1))
    return dict(auroc=auf, auroc_diff=auf - aur, ece=e, coverage_pos=np.mean(cov, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--targets", nargs="*", default=None)
    a = ap.parse_args()
    S = eval_sets()
    yv = S["val"][2]
    calf = Calibrator(ens("ablation_experts", "val"), yv, 0.1)
    targets = a.targets or [k for k in S if k not in ("val", "st_petersburg_incart")]
    rows = []
    for k in targets:
        _, meta, Y = S[k]
        valid = [j for j in range(Y.shape[1]) if 30 <= Y[:, j].sum() < len(Y)]
        Zf, Zr = ens("ablation_experts", k), ens("resnet1d", k)
        Pf = np.stack([calf.calibrated(Zf[:, j], j) for j in range(Y.shape[1])], 1)
        G = normalize(np.load(RESULTS / "resnet1d" / "seed0" / f"{k}_emb.npy"))
        schemes = {"record": np.arange(len(meta))}
        if k in ("sph", "ptbxl_test"):
            schemes["patient"] = meta["patient"].to_numpy()
        for m in (2, 4):
            schemes[f"similarity_m{m}"] = similarity_clusters(G, meta, m)
        point = {q: float(v[0]) for q, v in quantities(Y, Zf, Zr, Pf, calf, valid, np.ones((1, len(Y)), np.float32)).items()}
        for name, groups in schemes.items():
            rng = np.random.default_rng(7)
            vals = {q: [] for q in point}
            for b0 in range(0, a.B, 250):
                W = bootstrap_weights(groups, min(250, a.B - b0), rng)
                for q, v in quantities(Y, Zf, Zr, Pf, calf, valid, W).items():
                    vals[q].append(v)
            for q, v in vals.items():
                v = np.concatenate(v)
                rows.append(dict(target=k, scheme=name, n_records=len(Y), n_groups=len(np.unique(groups)),
                                 quantity=q, estimate=point[q], lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
            print(f"{k} {name}: {len(np.unique(groups))} groups", flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "cluster_sensitivity.csv", index=False)
    df = pd.DataFrame(rows)
    df["width"] = df.hi - df.lo
    base = df[df.scheme == "record"].set_index(["target", "quantity"])["width"]
    df["width_ratio"] = df.apply(lambda r: r.width / base[(r.target, r.quantity)], axis=1)
    df.to_csv(ROOT / "results" / "cluster_sensitivity.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.pivot_table(index=["target", "quantity"], columns="scheme", values="width_ratio").round(2))


if __name__ == "__main__":
    main()
