"""Seed ensemble: average the logits of all seeds of an arm -> <arm>_ensemble/seed0.

Only splits present in every seed are averaged. Embeddings are averaged too when all seeds have them (used for
domain weights in conformal.py). Thresholds and calibration are still fitted on the validation fold in evaluate.py.
Usage: python ensemble.py --arm resnet1d_superdiag cls_ml_superdiag
"""
import argparse

import numpy as np

from data import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", required=True)
    a = ap.parse_args()
    for arm in a.arm:
        seeds = sorted(p for p in (RESULTS / arm).glob("seed*") if (p / "val_logit.npy").exists())
        if len(seeds) < 2:
            print(f"{arm}: at least 2 seeds needed ({len(seeds)} found)")
            continue
        out = RESULTS / f"{arm}_ensemble" / "seed0"
        out.mkdir(parents=True, exist_ok=True)
        splits = set.intersection(*[{f.name[:-len("_logit.npy")] for f in s.glob("*_logit.npy")} for s in seeds])
        for k in sorted(splits):
            np.save(out / f"{k}_logit.npy", np.mean([np.load(s / f"{k}_logit.npy") for s in seeds], 0))
            if all((s / f"{k}_emb.npy").exists() for s in seeds):
                np.save(out / f"{k}_emb.npy",
                        np.mean([np.load(s / f"{k}_emb.npy").astype(np.float32) for s in seeds], 0).astype(np.float16))
        print(f"{arm}_ensemble: {len(seeds)} seeds, splits: {', '.join(sorted(splits))}", flush=True)


if __name__ == "__main__":
    main()
