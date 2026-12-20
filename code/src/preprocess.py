"""Bring raw ECGs to a common format: 12 leads in standard order, 100 Hz, 10 s (1000 samples), 0.5-40 Hz band-pass.

Output (data/processed/):
  <source>_X.npy          float16, (N, 12, 1000), mV
  <source>_meta.parquet   record, source, patient, age, sex, fs_original, strat_fold, dx_raw, class columns, fingerprint

Sources: ptbxl (official 1.0.3, 500 Hz records) and the Challenge 2021 external sources.
Usage: python preprocess.py [--sources ptbxl georgia ...] [--workers 6]
       python preprocess.py --relabel [--sources ...]   (recompute class columns from dx_raw only)
"""
import argparse
import ast
import hashlib
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

from labels import CLASSES, STANDARD_LEADS, scp_to_vector, snomed_to_vector, sph_statements, sph_to_vector

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
FS = 100
LENGTH = 10 * FS
CHALLENGE_SOURCES = ["georgia", "chapman_shaoxing", "ningbo", "cpsc_2018", "cpsc_2018_extra", "st_petersburg_incart"]
SOS = butter(2, [0.5, 40], btype="band", fs=FS, output="sos")


def standardise(sig, fs, names):
    """sig: (samples, leads) in mV -> (12, 1000) float32, or None."""
    names = [n.upper().replace("-", "") for n in names]
    try:
        idx = [names.index(d) for d in STANDARD_LEADS]
    except ValueError:
        return None
    sig = np.nan_to_num(sig[:, idx].T.astype(np.float64))
    fs = int(round(fs))
    if fs != FS:
        g = gcd(FS, fs)
        sig = resample_poly(sig, FS // g, fs // g, axis=1)
    n = sig.shape[1]
    if n < 3 * FS:
        return None
    if n >= LENGTH:  # centre crop
        start = (n - LENGTH) // 2
        sig = sig[:, start:start + LENGTH]
    else:  # zero pad
        sig = np.pad(sig, ((0, 0), (0, LENGTH - n)))
    sig = sosfiltfilt(SOS, sig, axis=1)
    return sig.astype(np.float32)


def fingerprint(sig):
    """Coarsely quantised lead II, for the duplicate audit."""
    q = np.round(sig[1, ::4] * 20).astype(np.int16)
    return hashlib.sha1(q.tobytes()).hexdigest()[:16]


def challenge_record(hea_path):
    hea_path = Path(hea_path)
    lines = hea_path.read_text().splitlines()
    first = lines[0].split()
    fs, n_leads = float(first[2]), int(first[1])
    names, gains = [], []
    for s in lines[1:1 + n_leads]:
        p = s.split()
        names.append(p[-1])
        gains.append(float(p[2].split("/")[0].split("(")[0]))
    age, sex, dx = np.nan, None, []
    for s in lines:  # header comments look like "# Age: 53"
        if not s.startswith("#") or ":" not in s:
            continue
        field, value = s.lstrip("#").split(":", 1)
        field, value = field.strip().lower(), value.strip()
        if field == "age":
            try:
                age = float(value)
            except ValueError:
                pass
        elif field == "sex":
            sex = value
        elif field == "dx":
            dx = [d.strip() for d in value.split(",") if d.strip()]
    # signal file name is read from the header (Challenge 2021 has e.g. S23074.hea -> JS23074.mat)
    mat_path = hea_path.parent / lines[1].split()[0]
    if not mat_path.exists():
        mat_path = hea_path.with_suffix(".mat")
    if not mat_path.exists():
        print(f"WARNING: signal file missing, skipped: {hea_path}", flush=True)
        return None
    mat = scipy.io.loadmat(str(mat_path))["val"].astype(np.float64)
    x = standardise((mat / np.array(gains)[:, None]).T, fs, names)
    if x is None:
        return None
    meta = dict(record=hea_path.stem, patient=hea_path.stem, age=age, sex=sex, fs_original=fs,
                strat_fold=-1, dx_raw=",".join(dx))
    meta.update(dict(zip(CLASSES, snomed_to_vector(dx))))
    meta["fingerprint"] = fingerprint(x)
    return x.astype(np.float16), meta


def ptbxl_record(row, root):
    rec = wfdb.rdrecord(str(root / row["filename_hr"]))
    x = standardise(rec.p_signal, rec.fs, rec.sig_name)
    if x is None:
        return None
    scp = ast.literal_eval(row["scp_codes"])
    meta = dict(record=str(row["ecg_id"]), patient=str(int(row["patient_id"])), age=row["age"],
                sex={0: "Male", 1: "Female"}.get(row["sex"]), fs_original=rec.fs,
                strat_fold=int(row["strat_fold"]), dx_raw=",".join(scp))
    meta.update(dict(zip(CLASSES, scp_to_vector(scp))))
    meta["fingerprint"] = fingerprint(x)
    return x.astype(np.float16), meta


def sph_nsr_branch(meta_csv):
    """Branch of the frozen NSR rule: code 20 when it occurs in at least 30 records."""
    n20 = sum(any(p == "20" for p, _ in sph_statements(a)) for a in pd.read_csv(meta_csv, dtype=str)["AHA_Code"])
    return n20 >= 30, n20


def sph_record(args):
    """One SPH record (HDF5, 12 x N at 500 Hz, mV, standard lead order)."""
    import h5py
    row, root, nsr_code20 = args
    with h5py.File(root / "records" / f"{row['ECG_ID']}.h5", "r") as f:
        sig = f["ecg"][()].astype(np.float64)
    x = standardise(sig.T, 500, STANDARD_LEADS)
    if x is None:
        return None
    age = pd.to_numeric(row.get("Age"), errors="coerce")
    meta = dict(record=row["ECG_ID"], patient=row["Patient_ID"], age=age,
                sex={"M": "Male", "F": "Female"}.get(row.get("Sex")), fs_original=500.0, strat_fold=-1,
                dx_raw=row["AHA_Code"])
    meta.update(dict(zip(CLASSES, sph_to_vector(row["AHA_Code"], nsr_code20))))
    meta["fingerprint"] = fingerprint(x)
    return x.astype(np.float16), meta


def _ptbxl_job(args):
    return ptbxl_record(*args)


def save(name, results):
    results = [r for r in results if r is not None]
    X = np.stack([r[0] for r in results])
    meta = pd.DataFrame([r[1] for r in results])
    meta.insert(1, "source", name)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{name}_X.npy", X)
    meta.to_parquet(OUT / f"{name}_meta.parquet", index=False)
    print(f"{name}: {len(meta)} records; positives: " + ", ".join(f"{c}={int(meta[c].sum())}" for c in CLASSES), flush=True)


def relabel(sources):
    """Recompute class columns from the stored dx_raw codes without re-reading signals."""
    for k in sources:
        f = OUT / f"{k}_meta.parquet"
        if not f.exists():
            continue
        m = pd.read_parquet(f)
        codes = m["dx_raw"].fillna("").str.split(",")
        Y = np.array([scp_to_vector(dict.fromkeys(c)) if k == "ptbxl" else snomed_to_vector(c) for c in codes])
        for j, c in enumerate(CLASSES):
            m[c] = Y[:, j]
        m.to_parquet(f, index=False)
        print(f"{k}: relabelled; " + ", ".join(f"{c}={int(m[c].sum())}" for c in CLASSES), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=["ptbxl"] + CHALLENGE_SOURCES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--relabel", action="store_true")
    a = ap.parse_args()
    if a.relabel:
        relabel(a.sources)
        return
    with ProcessPoolExecutor(a.workers) as ex:
        for k in a.sources:
            if k == "ptbxl":
                root = next(RAW.glob("ptbxl/*/ptbxl_database.csv")).parent
                db = pd.read_csv(root / "ptbxl_database.csv")
                res = list(ex.map(_ptbxl_job, [(r, root) for r in db.to_dict("records")], chunksize=64))
            elif k == "sph":
                root = RAW / "sph"
                nsr_code20, n20 = sph_nsr_branch(root / "metadata.csv")
                print(f"sph: code 20 in {n20} records -> NSR {'= code 20' if nsr_code20 else 'derived'}", flush=True)
                db = pd.read_csv(root / "metadata.csv", dtype=str)
                res = list(ex.map(sph_record, [(r, root, nsr_code20) for r in db.to_dict("records")], chunksize=64))
            else:
                heas = sorted((RAW / "challenge2021" / "training" / k).rglob("*.hea"))
                res = list(ex.map(challenge_record, heas, chunksize=64))
            save(k, res)


if __name__ == "__main__":
    main()
