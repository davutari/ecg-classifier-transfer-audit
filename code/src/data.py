"""Load processed data, PTB-XL splits and task labels.

Tasks:
  common    : labels.CLASSES (21 classes), defined on PTB-XL and on all external databases
  superdiag : PTB-XL superdiagnostic classes (NORM, MI, STTC, CD, HYP); PTB-XL only (literature comparison)
  all       : the 71 PTB-XL SCP statements; PTB-XL only (literature comparison)
For superdiag/all, unlabelled records are removed, as in Strodthoff et al (2021).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from labels import CLASSES

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "experiments"

# recommended PTB-XL split: folds 1-8 train, 9 validation (thresholds, calibration), 10 internal test
TRAIN_FOLDS, VAL_FOLDS, TEST_FOLDS = list(range(1, 9)), [9], [10]
EXTERNAL = ["georgia", "chapman_shaoxing", "ningbo", "cpsc_2018", "cpsc_2018_extra", "st_petersburg_incart"]
# Confirmation set, frozen after the analysis of the other databases (notes/confirmation_sph_frozen_2026-12-19.md). It joins the
# evaluation sets only when the environment variable ECG_CONFIRMATION=1 is set, so that the scripts that rewrite
# the outputs of every split leave the outputs of the other databases untouched; sph_predict.py writes the sph outputs.
CONFIRMATION = ["sph"]
if __import__("os").environ.get("ECG_CONFIRMATION") == "1":
    EXTERNAL = EXTERNAL + CONFIRMATION
PTBXL_SPLITS = ("train", "val", "ptbxl_test")


class Subset:
    """Lazy row subset of a memory-mapped array (fancy indexing would copy the whole array into RAM)."""

    def __init__(self, X, idx):
        self.X, self.idx = X, np.asarray(idx)
        self.shape = (len(self.idx),) + X.shape[1:]
        self.dtype = X.dtype

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        return np.asarray(self.X[self.idx[k]])

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self.X[self.idx])
        return a.astype(dtype) if dtype is not None else a


class NoSignals:
    """Stands in for a signal array that is not on this machine. A copy of the project without
    data/processed/*_X.npy still evaluates stored model outputs against the labels; any use of the signals
    says what is missing."""

    def __init__(self, source):
        self.source = source

    def _missing(self, *args, **kwargs):
        raise FileNotFoundError(f"data/processed/{self.source}_X.npy is not on this machine; see data/README.md")

    __len__ = __getitem__ = __array__ = _missing
    shape = dtype = property(_missing)


def load(source, mmap=True):
    f = PROCESSED / f"{source}_X.npy"
    X = np.load(f, mmap_mode="r" if mmap else None) if f.exists() else NoSignals(source)
    meta = pd.read_parquet(PROCESSED / f"{source}_meta.parquet")
    return X, meta


def rows(X, mask):
    """The records of a signal array selected by a boolean mask, read lazily."""
    return X if isinstance(X, NoSignals) else Subset(X, np.where(mask)[0])


def _scp_table():
    f = next(RAW.glob("ptbxl/*/scp_statements.csv"))
    return pd.read_csv(f, index_col=0)


def task_classes(task):
    if task == "common":
        return list(CLASSES)
    t = _scp_table()
    if task == "superdiag":
        return sorted(t.loc[t.diagnostic == 1, "diagnostic_class"].dropna().unique())
    if task == "all":
        return sorted(t.index)
    raise ValueError(task)


def labels(meta, task="common"):
    if task == "common":
        return meta[CLASSES].to_numpy(np.float32)
    classes = task_classes(task)
    t = _scp_table()
    y = np.zeros((len(meta), len(classes)), np.float32)
    for i, codes in enumerate(meta["dx_raw"].fillna("")):
        for k in filter(None, codes.split(",")):
            if task == "all" and k in t.index:
                y[i, classes.index(k)] = 1
            elif task == "superdiag" and k in t.index and t.at[k, "diagnostic"] == 1:
                y[i, classes.index(t.at[k, "diagnostic_class"])] = 1
    return y


def _excluded():
    if (PROCESSED / "excluded.csv").exists():  # output of duplicate_audit.py
        d = pd.read_csv(PROCESSED / "excluded.csv", dtype=str)
        return set(zip(d["source"], d["record"]))
    return set()


def ptbxl_splits(task="common"):
    X, meta = load("ptbxl")
    y_all = labels(meta, task)
    labelled = y_all.sum(1) > 0 if task != "common" else np.ones(len(meta), bool)
    out = {}
    for name, folds in zip(PTBXL_SPLITS, (TRAIN_FOLDS, VAL_FOLDS, TEST_FOLDS)):
        m = meta["strat_fold"].isin(folds).to_numpy() & labelled
        out[name] = (rows(X, m), meta[m].reset_index(drop=True), y_all[m])
    return out


def eval_sets(task="common"):
    """{name: (X, meta, y)}: validation, internal test and (common task) external databases without duplicates."""
    b = ptbxl_splits(task)
    sets = {"val": b["val"], "ptbxl_test": b["ptbxl_test"]}
    if task != "common":
        return sets
    excluded = _excluded()
    for k in EXTERNAL:
        if not (PROCESSED / f"{k}_meta.parquet").exists():
            continue
        X, meta = load(k)
        m = ~np.array([(k, r) in excluded for r in meta["record"]]) if excluded else np.ones(len(meta), bool)
        sets[k] = (rows(X, m), meta[m].reset_index(drop=True), labels(meta[m]))
    return sets
