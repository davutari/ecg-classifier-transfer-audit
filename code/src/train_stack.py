"""Arm E (stacked hybrid): ResNet1D embeddings + handcrafted features -> LightGBM.

The embeddings are the representation learned by train_resnet.py on the PTB-XL training split; LightGBM is also
trained on the training split only, with early stopping on the validation fold. Embedding source: resnet1d/seed<k>.
Usage: python train_stack.py --seed 0 [--source_arm resnet1d] [--emb_only]
"""
import argparse

import numpy as np

from data import RESULTS
from train_classic import feature_matrices, train_lgbm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source_arm", default="resnet1d")
    ap.add_argument("--emb_only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    src = RESULTS / a.source_arm / f"seed{a.seed}"
    name = ("emb_lgbm" if a.emb_only else "stack_lgbm") + ("" if a.source_arm == "resnet1d" else f"_{a.source_arm}")
    out = RESULTS / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    D, _ = feature_matrices()
    D2 = {}
    for k, (F, y) in D.items():
        f = src / f"{k}_emb.npy"
        if not f.exists():
            print(f"{k}: no embedding, skipped")
            continue
        G = np.load(f).astype(np.float32)
        D2[k] = (G if a.emb_only else np.concatenate([F, G], 1), y)
    for k, z in train_lgbm(D2, a.seed, a.workers).items():
        np.save(out / f"{k}_logit.npy", z)
    print(f"{name} seed{a.seed} done", flush=True)


if __name__ == "__main__":
    main()
