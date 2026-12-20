"""Cross-database duplicate audit.

1) Exact match: identical lead-II fingerprint (preprocess.py).
2) Near match: nearest-neighbour correlation > 0.99 of the normalised 250-point lead-II summary.
External records duplicating PTB-XL, and the second member of duplicates between external databases, are written to
data/processed/excluded.csv. Report: results/duplicate_audit.csv
"""
import numpy as np
import pandas as pd

from data import EXTERNAL, PROCESSED, ROOT, load

THRESHOLD = 0.99


def summary(X):
    v = np.asarray(X[:, 1, ::4], dtype=np.float32)
    v = v - v.mean(1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


def main():
    sources = ["ptbxl"] + [k for k in EXTERNAL if (PROCESSED / f"{k}_X.npy").exists()]
    metas, summaries = [], []
    for k in sources:
        X, m = load(k)
        metas.append(m[["source", "record", "fingerprint"]])
        summaries.append(summary(X))
    meta = pd.concat(metas, ignore_index=True)
    Z = np.concatenate(summaries)

    pairs = []
    for _, g in meta.groupby("fingerprint"):  # 1) exact
        if len(g) > 1 and g["source"].nunique() > 1:
            idx = g.index.tolist()
            for j in idx[1:]:
                pairs.append((idx[0], j, 1.0, "fingerprint"))
    for i0 in range(0, len(Z), 1024):  # 2) near (blockwise inner products)
        S = Z[i0:i0 + 1024] @ Z.T
        for a, b in zip(*np.where(S > THRESHOLD)):
            i, j = i0 + a, b
            if i < j and meta.at[i, "source"] != meta.at[j, "source"]:
                pairs.append((i, j, float(S[a, b]), "correlation"))

    rep = pd.DataFrame(pairs, columns=["i", "j", "similarity", "method"]).drop_duplicates(["i", "j"])
    rep["source_i"], rep["record_i"] = meta.loc[rep.i, "source"].values, meta.loc[rep.i, "record"].values
    rep["source_j"], rep["record_j"] = meta.loc[rep.j, "source"].values, meta.loc[rep.j, "record"].values
    (ROOT / "results").mkdir(exist_ok=True)
    rep.drop(columns=["i", "j"]).to_csv(ROOT / "results" / "duplicate_audit.csv", index=False)

    excluded = set()
    for r in rep.itertuples():
        if r.source_i == "ptbxl":
            excluded.add((r.source_j, r.record_j))
        elif r.source_j == "ptbxl":
            excluded.add((r.source_i, r.record_i))
        else:
            excluded.add((r.source_j, r.record_j))
    pd.DataFrame(sorted(excluded), columns=["source", "record"]).to_csv(PROCESSED / "excluded.csv", index=False)
    print(f"{len(rep)} pairs found; {len(excluded)} external records excluded")
    print(rep.groupby(["source_i", "source_j"]).size())


if __name__ == "__main__":
    main()
