"""Meta-models over the expert logits: the fusion of the paper and the full model with neighbour components.
The fusion is the arm ablation_experts (no components); the full model, with every component, is the arm cls_ml.

  Experts                        : logits of the ResNet1D, LightGBM and KAN experts
  Episodic memory (neighbours)   : ResNet embeddings of the PTB-XL training records; for a query, the k nearest
                                   records (cosine) are retrieved and their labels averaged with similarity weights
                                   (recollection); the mean similarity to them is a graded match score (familiarity)
  Meta-model                     : per-class logistic regression on all expert logits, the memory logit, familiarity,
                                   novelty scores (Isolation Forest, Mahalanobis) and familiarity x logit interactions
                                   (a gate that lets the reliance on each source vary with familiarity)

Leakage control: the memory holds the TRAINING split only; the meta-model is fitted on the VALIDATION fold with
5-fold cross-fitting, and the validation logits that are saved are out-of-fold, so that calibration and conformal
calibration on the validation fold (evaluate.py) are unbiased. Labels of external databases are never used.

Output arms: memory[_<task>]/seed<k> (memory alone; also <split>_familiarity.npy) and cls_ml[_<task>]/seed<k>.
Usage: python cls_ml.py --seeds 0 1 2 3 4 [--k 50] [--experts resnet1d lgbm kan] [--task common]
Ablation: python cls_ml.py --seeds 0 1 2 3 4 --experts resnet1d --components memory --name ablation_resnet_memory
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from data import RESULTS, eval_sets, ptbxl_splits


def normalize(G):
    G = G.astype(np.float32)
    return G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)


def memory_predict(Gm, Ym, Gq, k=50, temperature=0.05, block=2048):
    """Nearest-neighbour retrieval in the memory. Returns (probabilities N x C, familiarity N)."""
    P = np.zeros((len(Gq), Ym.shape[1]), np.float32)
    familiarity = np.zeros(len(Gq), np.float32)
    for i in range(0, len(Gq), block):
        S = Gq[i:i + block] @ Gm.T
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        s = np.take_along_axis(S, idx, 1)
        w = np.exp((s - s.max(1, keepdims=True)) / temperature)
        w /= w.sum(1, keepdims=True)
        P[i:i + block] = np.einsum("nk,nkc->nc", w, Ym[idx])
        familiarity[i:i + block] = s.mean(1)
    P = (P * k + Ym.mean(0)) / (k + 1)  # Laplace smoothing keeps the logit finite
    return P, familiarity


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


COMPONENTS = ["memory", "familiarity", "novelty", "gate"]


def meta_inputs(expert_z, memory_z, familiarity, novelty, j, components=COMPONENTS):
    """Meta-model inputs for class j. components selects the parts beyond the expert logits (ablation)."""
    t = familiarity[:, None]
    cols = [z[:, j:j + 1] for z in expert_z]
    if "memory" in components:
        cols.append(memory_z[:, j:j + 1])
    if "familiarity" in components:
        cols.append(t)
    if "novelty" in components:
        cols += [a[:, None] for a in novelty]
    if "gate" in components:  # familiarity x source: the reliance on each source may vary with familiarity
        cols += [z[:, j:j + 1] * t for z in expert_z]
        if "memory" in components:
            cols.append(memory_z[:, j:j + 1] * t)
    return np.hstack(cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--experts", nargs="+", default=["resnet1d", "lgbm", "kan"])
    ap.add_argument("--emb_arm", default="resnet1d")
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--task", default="common", choices=["common", "superdiag", "all"])
    ap.add_argument("--components", nargs="*", default=COMPONENTS, choices=COMPONENTS,
                    help="meta-model inputs beyond the expert logits (ablation; pass none to keep the experts only)")
    ap.add_argument("--name", default=None, help="output arm of an ablation (the memory arm is then not rewritten)")
    a = ap.parse_args()

    sets = eval_sets(a.task)
    ytr = ptbxl_splits(a.task)["train"][2]
    yv = sets["val"][2]
    anomaly = RESULTS / "anomaly"
    suffix = "" if a.task == "common" else f"_{a.task}"
    for t in a.seeds:
        ed = RESULTS / a.emb_arm / f"seed{t}"
        if not (ed / "train_emb.npy").exists():
            print(f"seed{t}: no embeddings, skipped")
            continue
        Gm = normalize(np.load(ed / "train_emb.npy"))
        inputs, fam = {}, {}
        for split in sets:
            if not all((RESULTS / e / f"seed{t}" / f"{split}_logit.npy").exists() for e in a.experts):
                continue
            Pm, fam[split] = memory_predict(Gm, ytr, normalize(np.load(ed / f"{split}_emb.npy")), a.k)
            experts = [np.load(RESULTS / e / f"seed{t}" / f"{split}_logit.npy") for e in a.experts]
            nov = [np.load(anomaly / m / f"{split}_score.npy") for m in ("iforest", "mahalanobis")
                   if (anomaly / m / f"{split}_score.npy").exists()]
            nov = [s for s in nov if len(s) == len(Pm)]  # skip if the task filter changed the number of records
            inputs[split] = (experts, logit(Pm), fam[split], nov)
        if "val" not in inputs:
            print(f"seed{t}: validation inputs missing, skipped")
            continue

        if a.name is None:
            md = RESULTS / f"memory{suffix}" / f"seed{t}"  # memory alone
            md.mkdir(parents=True, exist_ok=True)
            for split, (_, zm, _, _) in inputs.items():
                np.save(md / f"{split}_logit.npy", zm)
                np.save(md / f"{split}_familiarity.npy", fam[split])

        # meta-model: per class, 5-fold cross-fitting on validation
        cd = RESULTS / (a.name or f"cls_ml{suffix}") / f"seed{t}"
        cd.mkdir(parents=True, exist_ok=True)
        out = {k: np.zeros((len(v[1]), yv.shape[1]), np.float32) for k, v in inputs.items()}
        for j in range(yv.shape[1]):
            Xv = meta_inputs(*inputs["val"], j, a.components)
            yj = yv[:, j]
            if yj.sum() < 10:  # very rare class: pass the first expert's logit through
                for k, v in inputs.items():
                    out[k][:, j] = v[0][0][:, j]
                continue
            skf = StratifiedKFold(5, shuffle=True, random_state=t)
            for tr, te in skf.split(Xv, yj):
                sc = StandardScaler().fit(Xv[tr])
                m = LogisticRegression(C=a.C, max_iter=3000).fit(sc.transform(Xv[tr]), yj[tr])
                out["val"][te, j] = m.decision_function(sc.transform(Xv[te]))
            sc = StandardScaler().fit(Xv)
            m = LogisticRegression(C=a.C, max_iter=3000).fit(sc.transform(Xv), yj)
            for k, v in inputs.items():
                if k != "val":
                    out[k][:, j] = m.decision_function(sc.transform(meta_inputs(*v, j, a.components)))
        for k, z in out.items():
            np.save(cd / f"{k}_logit.npy", z)
            if a.name is None:
                np.save(cd / f"{k}_emb.npy", np.load(ed / f"{k}_emb.npy"))  # for domain weights in conformal.py
        print(f"seed{t}: {cd.parent.name} written ({', '.join(inputs)})", flush=True)


if __name__ == "__main__":
    main()
