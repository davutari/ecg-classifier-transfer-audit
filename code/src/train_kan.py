"""Arm D: Kolmogorov-Arnold network (KAN) on handcrafted features, and a width-matched MLP baseline.

B-spline edge functions (Liu et al 2024; "efficient-kan" formulation), SiLU base term, L1 penalty on spline
coefficients. Input: features standardised with train_classic.Scaler.
Also writes feature_importance.csv (mean absolute output of first-layer edge functions; KAN only).

Usage: python train_kan.py --seed 0 [--hidden 64] [--grid 5] [--feature_set mrmr_40] [--mlp] [--task common]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import RESULTS
from train_classic import Scaler, feature_matrices
from train_resnet import macro_auc


class KANLayer(nn.Module):
    def __init__(self, n_in, n_out, grid=5, order=3, bounds=(-3.0, 3.0)):
        super().__init__()
        h = (bounds[1] - bounds[0]) / grid
        g = torch.arange(-order, grid + order + 1, dtype=torch.float32) * h + bounds[0]
        self.register_buffer("grid", g.expand(n_in, -1).contiguous())
        self.order, self.bounds = order, bounds
        self.base = nn.Parameter(torch.empty(n_out, n_in))
        self.spline = nn.Parameter(torch.randn(n_out, n_in, grid + order) * 0.1 / np.sqrt(n_in))
        self.scale = nn.Parameter(torch.ones(n_out, n_in))
        nn.init.kaiming_uniform_(self.base, a=np.sqrt(5))

    def bspline(self, x):
        g, k = self.grid, self.order
        x = x.unsqueeze(-1)
        B = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for p in range(1, k + 1):
            B = ((x - g[:, :-(p + 1)]) / (g[:, p:-1] - g[:, :-(p + 1)]) * B[..., :-1]
                 + (g[:, p + 1:] - x) / (g[:, p + 1:] - g[:, 1:-p]) * B[..., 1:])
        return B  # (N, in, grid+order)

    def forward(self, x):
        x = x.clamp(self.bounds[0] + 1e-4, self.bounds[1] - 1e-4)
        base = F.linear(F.silu(x), self.base)
        w = self.spline * self.scale.unsqueeze(-1)
        return base + torch.einsum("nik,oik->no", self.bspline(x), w)

    @torch.no_grad()
    def edge_magnitude(self, x):
        """Mean |phi(x)| of each (output, input) edge -> per-input importance."""
        x = x.clamp(self.bounds[0] + 1e-4, self.bounds[1] - 1e-4)
        phi = torch.einsum("nik,oik->noi", self.bspline(x), self.spline * self.scale.unsqueeze(-1))
        phi = phi + self.base.unsqueeze(0) * F.silu(x).unsqueeze(1)
        return phi.abs().mean((0, 1))

    def l1(self):
        return self.spline.abs().mean()


class KAN(nn.Module):
    def __init__(self, sizes, grid):
        super().__init__()
        self.layers = nn.ModuleList(KANLayer(a, b, grid) for a, b in zip(sizes[:-1], sizes[1:]))
        self.norms = nn.ModuleList(nn.LayerNorm(b) for b in sizes[1:-1])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.norms):
                x = torch.tanh(self.norms[i](x)) * 2.5  # keep within the next layer's grid range
        return x


class MLP(nn.Module):
    """Comparison baseline for the KAN: same widths, SiLU, LayerNorm."""

    def __init__(self, sizes, *_):
        super().__init__()
        layers = []
        for a, b in zip(sizes[:-2], sizes[1:-1]):
            layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU(), nn.Dropout(0.1)]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)
        self.layers = []

    def forward(self, x):
        return self.net(x.clamp(-5, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)  # validation sweep: 16->0.905, 32->0.906, 64->0.914
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--l1", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--feature_set", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mlp", action="store_true", help="width-matched MLP instead of the KAN")
    ap.add_argument("--name", default=None)
    ap.add_argument("--task", default="common", choices=["common", "superdiag", "all"])
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.workers)
    name = a.name or (("mlp" if a.mlp else "kan") + (f"_{a.feature_set}" if a.feature_set else "")
                      + ("" if a.task == "common" else f"_{a.task}"))
    out = RESULTS / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    D, names = feature_matrices(a.feature_set, a.task)
    sc = Scaler().fit(D["train"][0])
    T = {k: (torch.from_numpy(sc.transform(F_)), torch.from_numpy(y)) for k, (F_, y) in D.items()}
    Xtr, ytr = T["train"]
    model = (MLP if a.mlp else KAN)([Xtr.shape[1], a.hidden, ytr.shape[1]], a.grid)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    pos = ytr.mean(0).clamp(1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.sqrt((1 - pos) / pos))

    best, wait = -1, 0
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        for i in torch.randperm(len(Xtr)).split(256):
            opt.zero_grad()
            loss = loss_fn(model(Xtr[i]), ytr[i]) + a.l1 * sum(layer.l1() for layer in model.layers)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            auc = macro_auc(T["val"][1].numpy(), model(T["val"][0]).numpy())
        if ep % 10 == 0:
            print(dict(epoch=ep, val_auroc=round(auc, 4), seconds=round(time.time() - t0, 1)), flush=True)
        if auc > best:
            best, wait = auc, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            wait += 1
            if wait >= a.patience:
                break
    print(f"best validation AUROC {best:.4f}", flush=True)
    model.load_state_dict(torch.load(out / "model.pt"))
    model.eval()
    with torch.no_grad():
        for k, (X, _) in T.items():
            if k != "train":
                np.save(out / f"{k}_logit.npy", model(X).numpy())
        if a.mlp:
            return
        imp = model.layers[0].edge_magnitude(Xtr[:5000]).numpy()
    pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False).to_csv(
        out / "feature_importance.csv", index=False)


if __name__ == "__main__":
    main()
