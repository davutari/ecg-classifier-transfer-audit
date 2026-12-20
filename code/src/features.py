"""Handcrafted features (identical for every source, 100 Hz).

Per lead: amplitude statistics, skewness/kurtosis, zero-crossing rate, relative band powers.
Rhythm (lead II, NeuroKit2 R-peaks): heart rate, RR variability, irregularity.
Averaged beat template (II, V1, V5): QRS amplitude, R/S ratio, T-wave polarity, QRS width.
Output: data/processed/<source>_features.parquet
Usage: python features.py [--sources ...] [--workers 6]
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from data import EXTERNAL, PROCESSED, load
from labels import STANDARD_LEADS as LEADS

FS = 100
BANDS = [(0.5, 5), (5, 15), (15, 40)]


def rhythm(ii):
    out = dict(hr=np.nan, rr_sd=np.nan, rr_cv=np.nan, rmssd=np.nan, pnn_diff=np.nan, n_beats=0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = nk.ecg_peaks(ii, sampling_rate=FS, method="neurokit")
        r = np.asarray(info["ECG_R_Peaks"])
    except Exception:  # noqa: BLE001
        return out, np.array([], int)
    out["n_beats"] = len(r)
    if len(r) >= 3:
        rr = np.diff(r) / FS
        d = np.diff(rr)
        out.update(hr=60 / rr.mean(), rr_sd=rr.std(), rr_cv=rr.std() / rr.mean(),
                   rmssd=np.sqrt(np.mean(d ** 2)) if len(d) else np.nan,
                   pnn_diff=np.mean(np.abs(d) > 0.05) if len(d) else np.nan)
    return out, r


def template(x, r):
    out = {}
    r = r[(r > 25) & (r < x.shape[1] - 45)]
    for name in ["II", "V1", "V5"]:
        lead = x[LEADS.index(name)]
        if len(r) < 2:
            out.update({f"{name}_qrs_amp": np.nan, f"{name}_rs": np.nan, f"{name}_t": np.nan, f"{name}_qrs_width": np.nan})
            continue
        s = np.mean([lead[i - 25:i + 45] for i in r], 0)  # -250..+450 ms
        qrs = s[15:37]  # -100..+120 ms
        t = s[45:70]  # +200..+450 ms
        thr = 0.3 * np.abs(qrs).max()
        out.update({f"{name}_qrs_amp": qrs.max() - qrs.min(), f"{name}_rs": qrs.max() / (abs(qrs.min()) + 1e-3),
                    f"{name}_t": t[np.argmax(np.abs(t))], f"{name}_qrs_width": (np.abs(qrs) > thr).sum() / FS})
    return out


def record_features(x):
    x = np.asarray(x, dtype=np.float64)
    feat = {}
    f, P = welch(x, fs=FS, nperseg=256, axis=1)
    total = P[:, (f >= 0.5) & (f <= 40)].sum(1) + 1e-12
    for k, name in enumerate(LEADS):
        v = x[k]
        p = np.percentile(v, [1, 5, 50, 95, 99])
        feat.update({f"{name}_std": v.std(), f"{name}_p01": p[0], f"{name}_p05": p[1], f"{name}_p50": p[2],
                     f"{name}_p95": p[3], f"{name}_p99": p[4], f"{name}_range": p[4] - p[0],
                     f"{name}_skew": skew(v), f"{name}_kurt": kurtosis(v),
                     f"{name}_zcr": np.mean(np.diff(np.sign(v - v.mean())) != 0)})
        for lo, hi in BANDS:
            feat[f"{name}_bp_{lo}_{hi}"] = P[k, (f >= lo) & (f < hi)].sum() / total[k]
    r_feat, r = rhythm(x[LEADS.index("II")])
    feat.update(r_feat)
    feat.update(template(x, r))
    return feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=["ptbxl"] + EXTERNAL)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for k in a.sources:
            if not (PROCESSED / f"{k}_X.npy").exists():
                print(f"{k}: no processed data, skipped")
                continue
            X, meta = load(k, mmap=False)
            df = pd.DataFrame(list(ex.map(record_features, X, chunksize=128)))
            df.insert(0, "record", meta["record"].values)
            df.to_parquet(PROCESSED / f"{k}_features.parquet", index=False)
            print(f"{k}: {df.shape}", flush=True)


if __name__ == "__main__":
    main()
