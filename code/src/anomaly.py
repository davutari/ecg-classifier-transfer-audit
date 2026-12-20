"""Out-of-distribution (anomaly) scores. All fitted on the PTB-XL TRAINING split only; larger = more anomalous.

iforest     : Isolation Forest on standardised handcrafted features
autoencoder : 1D convolutional autoencoder on raw signals; score = per-record mean squared reconstruction error
mahalanobis : shared-covariance Mahalanobis distance on ResNet1D embeddings (train_resnet.py, seed 0)

Output: results/experiments/anomaly/<method>/<split>_score.npy
Usage: python anomaly.py --methods iforest autoencoder mahalanobis
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest

from data import RESULTS, eval_sets, ptbxl_splits
from train_classic import Scaler, feature_matrices
from train_resnet import prepare

OUT = RESULTS / "anomaly"


def save(method, scores):
    d = OUT / method
    d.mkdir(parents=True, exist_ok=True)
    for k, s in scores.items():
        np.save(d / f"{k}_score.npy", s.astype(np.float32))
        print(f"{method} {k}: median {np.median(s):.4g}", flush=True)


def iforest(workers):
    D, _ = feature_matrices()
    sc = Scaler().fit(D["train"][0])
    m = IsolationForest(n_estimators=500, random_state=0, n_jobs=workers).fit(sc.transform(D["train"][0]))
    save("iforest", {k: -m.score_samples(sc.transform(F)) for k, (F, _) in D.items() if k != "train"})


class Autoencoder(nn.Module):
    def __init__(self, ch=(32, 64, 64), z=32):
        super().__init__()
        enc, cin = [], 12
        for c in ch:
            enc += [nn.Conv1d(cin, c, 9, 2, 4), nn.BatchNorm1d(c), nn.GELU()]
            cin = c
        enc += [nn.Conv1d(cin, z, 1)]  # bottleneck: 32 channels x 125 samples
        dec, cin = [nn.Conv1d(z, ch[-1], 1), nn.GELU()], ch[-1]
        for c in list(ch[::-1][1:]) + [32]:
            dec += [nn.ConvTranspose1d(cin, c, 8, 2, 3), nn.BatchNorm1d(c), nn.GELU()]
            cin = c
        dec += [nn.Conv1d(cin, 12, 9, 1, 4)]
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.dec(self.enc(x))


@torch.no_grad()
def autoencoder_score(m, X, bs=512):
    m.eval()
    out = []
    for i in range(0, len(X), bs):
        x = prepare(X[i:i + bs])
        out.append(((m(x) - x) ** 2).mean((1, 2)).numpy())
    return np.concatenate(out)


def autoencoder(workers, epochs=15):
    torch.manual_seed(0)
    torch.set_num_threads(workers)
    Xtr = np.asarray(ptbxl_splits()["train"][0], dtype=np.float16)
    m = Autoencoder()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for ep in range(epochs):
        m.train()
        t0, total = time.time(), 0.0
        for i in torch.randperm(len(Xtr)).split(128):
            x = prepare(Xtr[np.sort(i.numpy())])
            opt.zero_grad()
            loss = ((m(x) - x) ** 2).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(i)
        print(f"autoencoder epoch {ep}: MSE {total / len(Xtr):.5f} ({time.time() - t0:.0f} s)", flush=True)
    (OUT / "autoencoder").mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), OUT / "autoencoder" / "model.pt")
    save("autoencoder", {k: autoencoder_score(m, X) for k, (X, _, _) in eval_sets().items()})


def mahalanobis(seed=0):
    d = RESULTS / "resnet1d" / f"seed{seed}"
    G = np.load(d / "train_emb.npy").astype(np.float64)
    mu = G.mean(0)
    P = LedoitWolf().fit(G - mu).precision_
    scores = {}
    for f in d.glob("*_emb.npy"):
        k = f.name[:-len("_emb.npy")]
        if k == "train":
            continue
        H = np.load(f).astype(np.float64) - mu
        scores[k] = np.einsum("ij,jk,ik->i", H, P, H)
    save("mahalanobis", scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["iforest", "autoencoder", "mahalanobis"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for m in a.methods:
        {"iforest": lambda: iforest(a.workers), "autoencoder": lambda: autoencoder(a.workers),
         "mahalanobis": mahalanobis}[m]()


if __name__ == "__main__":
    main()
