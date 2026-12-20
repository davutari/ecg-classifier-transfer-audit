"""Regenerate logits and embeddings for all evaluation sets from saved ResNet1D models.

Use when external data become available after training, or when the exclusion list changes; no retraining needed.
Usage: python predict.py --arm resnet1d [--width small] [--task common]
"""
import argparse

import numpy as np
import torch

import train_resnet
from data import RESULTS, eval_sets
from train_resnet import WIDTHS, ResNet1D, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="resnet1d")
    ap.add_argument("--width", choices=list(WIDTHS), default="small")
    ap.add_argument("--task", default="common", choices=["common", "superdiag", "all"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--norm", choices=["none", "record"], default=None, help="default: record if the arm name contains _norm")
    a = ap.parse_args()
    train_resnet.NORM = a.norm or ("record" if "_norm" in a.arm else "none")
    torch.set_num_threads(a.workers)
    sets = eval_sets(a.task)
    n_classes = sets["val"][2].shape[1]
    for d in sorted((RESULTS / a.arm).glob("seed*")):
        if not (d / "model.pt").exists():
            continue
        m = ResNet1D(n_classes, WIDTHS[a.width])
        m.load_state_dict(torch.load(d / "model.pt"))
        for split, (X, _, _) in sets.items():
            z, g = predict(m, X, emb=True)
            np.save(d / f"{split}_logit.npy", z)
            np.save(d / f"{split}_emb.npy", g)
        print(f"{d.name}: {', '.join(f'{k}={len(v[1])}' for k, v in sets.items())}", flush=True)


if __name__ == "__main__":
    main()
