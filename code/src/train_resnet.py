"""Arm A: small 1D ResNet trained from scratch on PTB-XL (CPU-friendly).

Usage: python train_resnet.py --seed 0 [--task common|superdiag|all] [--epochs 30] [--width small|medium] [--norm none|record]
Output: results/experiments/resnet1d[_<task>][_medium][_norm]/seed<k>/<split>_logit.npy, <split>_emb.npy,
        train_emb.npy, model.pt, train_log.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import RESULTS, eval_sets, ptbxl_splits


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(self.drop(y)))
        return torch.relu(y + self.short(x))


class ResNet1D(nn.Module):
    def __init__(self, n_classes, widths=(32, 32, 64, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, widths[0], 15, 2, 7, bias=False), nn.BatchNorm1d(widths[0]), nn.ReLU())
        layers, cin = [], widths[0]
        for i, c in enumerate(widths):
            layers.append(Block(cin, c, 1 if i == 0 else 2))
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * cin, n_classes)

    def embed(self, x):
        h = self.body(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], 1)

    def forward(self, x):
        return self.head(self.embed(x))


WIDTHS = {"small": (32, 32, 64, 64, 128), "medium": (64, 64, 128, 128, 256)}
NORM = "none"  # "record": per-record, per-lead z-score (removes amplitude information; ablation)


def prepare(X):
    x = np.clip(np.asarray(X, dtype=np.float32), -5, 5)
    if NORM == "record":
        x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-3)
    return torch.from_numpy(x)


@torch.no_grad()
def predict(model, X, bs=512, emb=False):
    model.eval()
    z, g = [], []
    for i in range(0, len(X), bs):
        h = model.embed(prepare(X[i:i + bs]))
        z.append(model.head(h).numpy())
        g.append(h.numpy().astype(np.float16))
    return (np.concatenate(z), np.concatenate(g)) if emb else np.concatenate(z)


def macro_auc(y, s):
    aucs = [roc_auc_score(y[:, j], s[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(aucs))


def main():
    global NORM
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="common", choices=["common", "superdiag", "all"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", choices=list(WIDTHS), default="small")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--norm", choices=["none", "record"], default="none")
    ap.add_argument("--name", default=None, help="output arm name (default resnet1d[_task][_medium][_norm])")
    ap.add_argument("--rerun", action="store_true", help="retrain even if already complete")
    a = ap.parse_args()
    NORM = a.norm
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.workers)

    name = a.name or ("resnet1d" + ("" if a.task == "common" else f"_{a.task}")
                      + ("" if a.width == "small" else f"_{a.width}") + ("" if a.norm == "none" else "_norm"))
    out = RESULTS / name / f"seed{a.seed}"
    if (out / "train_log.csv").exists() and (out / "ptbxl_test_logit.npy").exists() and not a.rerun:
        print(f"{name} seed{a.seed} already complete, skipped (use --rerun to force)", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    b = ptbxl_splits(a.task)
    Xtr, _, ytr = b["train"]
    Xtr = np.asarray(Xtr, dtype=np.float16)
    Xva, _, yva = b["val"]

    model = ResNet1D(ytr.shape[1], WIDTHS[a.width])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * int(np.ceil(len(Xtr) / a.bs)))
    pos = ytr.mean(0).clip(1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.sqrt((1 - pos) / pos), dtype=torch.float32))

    best, wait, log = -1, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, total = time.time(), 0.0
        order = np.random.permutation(len(Xtr))
        for i in range(0, len(order), a.bs):
            j = np.sort(order[i:i + a.bs])
            x = prepare(Xtr[j])
            x = x * torch.empty(len(j), 1, 1).uniform_(0.8, 1.2)  # light augmentation: amplitude scaling
            x = torch.roll(x, int(np.random.randint(-100, 100)), dims=-1)  # and circular shift
            opt.zero_grad()
            loss = loss_fn(model(x), torch.from_numpy(ytr[j]))
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(j)
        auc = macro_auc(yva, predict(model, Xva))
        log.append(dict(epoch=ep, loss=total / len(Xtr), val_auroc=auc, seconds=time.time() - t0))
        print(log[-1], flush=True)
        if auc > best:
            best, wait = auc, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            wait += 1
            if wait >= a.patience:
                break
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)

    model.load_state_dict(torch.load(out / "model.pt"))
    np.save(out / "train_emb.npy", predict(model, Xtr, emb=True)[1])  # for the memory and Mahalanobis
    for split, (X, meta, _) in eval_sets(a.task).items():
        z, g = predict(model, X, emb=True)
        np.save(out / f"{split}_logit.npy", z)
        np.save(out / f"{split}_emb.npy", g)
        print(f"{split}: {len(meta)} records predicted", flush=True)


if __name__ == "__main__":
    main()
