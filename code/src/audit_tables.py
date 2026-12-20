"""Tables of the transfer-audit manuscript (2026-12-20), written as Markdown to manuscript/tables/.

Models: ResNet1D, LightGBM, KAN and their fusion (arm ablation_experts: logistic meta-model per class on the three
expert logits). Test sets: PTB-XL test fold, the five reused Challenge databases and SPH (confirmation set; needs
ECG_CONFIRMATION=1). Every number is computed here from the stored outputs or read from the result files of the
revision analyses, so text and tables cannot drift apart.
Tables: databases, auroc, calibration, label_conventions, conformal, local, sph_tests (main);
        s_auroc_seeds, s_local_db, s_sensitivity (supplement).
Usage: ECG_CONFIRMATION=1 python audit_tables.py [name ...]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import RESULTS, ROOT, eval_sets, ptbxl_splits
from evaluate import Calibrator, ece
from labels import CLASSES
from label_semantics import conventions, heart_rate
from sph_confirm import bootstrap_weights, weighted_auroc
from report import DASH, f, write

assert os.environ.get("ECG_CONFIRMATION") == "1", "set ECG_CONFIRMATION=1 so that SPH is loaded"
RES = ROOT / "results"
TEST = ["ptbxl_test", "ningbo", "chapman_shaoxing", "georgia", "cpsc_2018", "cpsc_2018_extra", "sph"]
REUSED = TEST[1:6]
NAME = {"ptbxl_test": "PTB-XL test", "ningbo": "Ningbo", "chapman_shaoxing": "Chapman–Shaoxing",
        "georgia": "Georgia", "cpsc_2018": "CPSC 2018", "cpsc_2018_extra": "CPSC-Extra", "sph": "SPH",
        "ptbxl_all": "PTB-XL (all)"}
ARMS = ["resnet1d", "lgbm", "kan", "ablation_experts"]
ARM = {"resnet1d": "ResNet1D", "lgbm": "LightGBM", "kan": "KAN", "ablation_experts": "Fusion"}
J = {c: i for i, c in enumerate(CLASSES)}
S = eval_sets()
YV = S["val"][2]
B = 1000
BUDGET = 0.20  # deferral budget: share of two-label sets, after the 80% retention of Garcia2026 and Kwon2026


def seeds(arm, k):
    return [np.load(p / f"{k}_logit.npy") for p in sorted((RESULTS / arm).glob("seed*")) if (p / f"{k}_logit.npy").exists()]


def ens(arm, k):
    return np.mean(seeds(arm, k), 0)


def valid(y):
    return [j for j in range(y.shape[1]) if 30 <= y[:, j].sum() < len(y)]


def macro_auc(y, z):
    return float(np.mean([roc_auc_score(y[:, j], z[:, j]) for j in valid(y)]))


def groups(k):
    meta = S[k][1]
    return meta["patient"].to_numpy() if k in ("ptbxl_test", "sph") else np.arange(len(meta))


def pct(x, d=1):
    return f(100 * x, d)


def ci(lo, hi, d=3, signed=False):
    g = (lambda v: f"{v:+.{d}f}".replace("-", "−")) if signed else (lambda v: f"{v:.{d}f}")
    return f"{g(lo)} to {g(hi)}"


# ------------------------------------------------------------------------------------------------------- tables
def databases():
    full = ptbxl_splits()
    origin = {"georgia": "USA, Emory University", "chapman_shaoxing": "China, Shaoxing", "ningbo": "China, Ningbo",
              "cpsc_2018": "China, 11 hospitals", "cpsc_2018_extra": "China, 11 hospitals",
              "sph": "China, Jinan", "ptbxl_test": "Germany"}

    def row(name, meta, y, cls, place):
        age = pd.to_numeric(meta["age"], errors="coerce")
        return [name, place, f"{len(meta):,}".replace(",", " "), f(100 * (meta["sex"] == "Female").mean(), 1),
                f"{age.median():.0f} ({age.quantile(.25):.0f}{DASH}{age.quantile(.75):.0f})", cls,
                f(float(y.sum(1).mean()), 2)]
    rows = ["PTB-XL, source database", row("Folds 1–8, training", full["train"][1], full["train"][2], DASH, "Germany"),
            row("Fold 9, validation and calibration", S["val"][1], S["val"][2], DASH, "")]
    for k in TEST:
        _, meta, y = S[k]
        rows.append(row("Fold 10, internal test" if k == "ptbxl_test" else NAME[k], meta, y, len(valid(y)),
                        "" if k == "ptbxl_test" else origin[k]))
        if k == "ptbxl_test":
            rows += [None, "Reused external databases"]
        if k == "cpsc_2018_extra":
            rows += [None, "Confirmation database, opened after the hypotheses were frozen"]
    total = sum(len(S[k][1]) for k in REUSED)
    write("databases", ["Database", "Origin", "Records", "Female<br>(%)", "Age, median<br>(IQR)", "Classes",
                        "Labels per<br>record"], rows, align=["l", "l", "r", "r", "r", "r", "r"],
          notes=f"Classes: number of the 21 harmonised classes with at least 30 positive records. Labels per record: "
                f"mean number of the 21 classes present. CPSC-Extra is the part of the CPSC 2018 data that was not "
                f"used in that challenge. Records of the five reused databases after removal of duplicates: "
                f"{total:,}. SPH: 25 770 records of 24 666 patients.".replace(",", " "))


def auroc():
    """Seed mean ± SD per model; ensemble difference fusion - ResNet1D with bootstrap interval and Holm."""
    rows, diffs = [], {}
    for arm in ARMS:
        cells = []
        for k in TEST:
            v = [macro_auc(S[k][2], z) for z in seeds(arm, k)]
            cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
        rows.append([ARM[arm]] + cells)
    rows.append(None)
    ens_row, d_row, seed_row, ci_row, p_row = ["Fusion, 5-seed ensemble"], ["Difference"], \
        ["Seed SD of the paired difference"], ["95% interval"], ["Holm-adjusted p"]
    praw = {}
    for k in TEST:
        y = S[k][2]
        zf, zr = ens("ablation_experts", k), ens("resnet1d", k)
        V = valid(y)
        ens_row.append(f"{macro_auc(y, zf):.3f}")
        point = macro_auc(y, zf) - macro_auc(y, zr)
        rng = np.random.default_rng(11)
        bs = []
        for b0 in range(0, B, 250):
            W = bootstrap_weights(groups(k), 250, rng)
            bs.append(np.mean([weighted_auroc(y[:, j], zf[:, j], W) - weighted_auroc(y[:, j], zr[:, j], W)
                               for j in V], 0))
        bs = np.concatenate(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        sd_seed = np.std([macro_auc(y, a) - macro_auc(y, b) for a, b in
                          zip(seeds("ablation_experts", k), seeds("resnet1d", k))], ddof=1)
        diffs[k] = dict(point=point, lo=lo, hi=hi, sd_boot=float(np.std(bs, ddof=1)), sd_seed=float(sd_seed))
        praw[k] = (1 + np.sum(bs <= 0)) / (len(bs) + 1)
        d_row.append(f"{point:+.4f}".replace("-", "−"))
        seed_row.append(f"{sd_seed:.4f}")
        ci_row.append(ci(lo, hi, 4, True))
    # Holm over the six exploratory sets; SPH: the frozen H4 test
    ex = [k for k in TEST if k != "sph"]
    order = sorted(ex, key=lambda k: praw[k])
    holm, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ex) - i) * praw[k]))
        holm[k] = run
    h4 = json.load(open(RES / "sph_confirmation.json"))["H4"]
    for k in TEST:
        p = h4["p_holm"] if k == "sph" else holm[k]
        p_row.append("< 0.001" if p < 0.001 else f"{p:.3f}")
    rows = [r for r in rows if r is not None] + [d_row, ci_row, seed_row, p_row]
    pd.DataFrame(diffs).T.assign(p_raw=pd.Series(praw), p_holm=pd.Series(holm)).to_csv(RES / "audit_auroc_diff.csv")
    cols = list(zip(*[r[1:] for r in rows]))  # one row per test set
    out = []
    for k, c in zip(TEST, cols):
        if k == "ningbo":
            out += [None, "Reused external databases"]
        if k == "sph":
            out += [None, "Confirmation database"]
        out.append([NAME[k]] + [x.replace(" to ", "<br>to ") if "to" in x else x for x in c])
    write("auroc", ["Test set", "ResNet1D", "LightGBM", "KAN", "Fusion", "Difference", "95% interval", "Seed SD",
                    "Holm p"], out,
          groups=[[("", 1), ("Single models, mean ± SD over seeds", 4), ("Fusion minus ResNet1D, ensembles", 4)]],
          notes="Macro AUROC over the classes with at least 30 positive records, mean ± SD over five seeds, models "
                "trained on PTB-XL and applied without fine-tuning. Fusion: a logistic meta-model per class on the "
                "logits of the three experts. Interval: percentile bootstrap with 1 000 resamples of records, of "
                "patients on PTB-XL and SPH. p: one-sided bootstrap p of a difference of at most zero, Holm-adjusted "
                "over the six exploratory test sets; for SPH the frozen hypothesis H4, Holm-adjusted over the four "
                "frozen tests with 2 000 patient resamples. Seed SD: standard deviation over the five seeds of the "
                "difference between the fusion and the ResNet1D of the same seed.")


def calibration():
    cf, cr = Calibrator(ens("ablation_experts", "val"), YV, 0.1), Calibrator(ens("resnet1d", "val"), YV, 0.1)
    head = ["Quantity"] + [NAME[k] for k in TEST]
    rows = {q: [q] for q in ["Macro ECE, ResNet1D", "Macro ECE, fusion", "Macro Brier score, fusion",
                             "ECE of NSR", "ECE of SB", "Share of NSR and SB in summed ECE (%)",
                             "Macro ECE without NSR and SB"]}
    out = []
    for k in TEST:
        y = S[k][2]
        V = valid(y)
        zf, zr = ens("ablation_experts", k), ens("resnet1d", k)
        ef = {j: ece(y[:, j], cf.calibrated(zf[:, j], j)) for j in V}
        er = [ece(y[:, j], cr.calibrated(zr[:, j], j)) for j in V]
        br = np.mean([np.mean((cf.calibrated(zf[:, j], j) - y[:, j]) ** 2) for j in V])
        tot = sum(ef.values())
        share = sum(ef.get(J[c], 0) for c in ("NSR", "SB")) / tot
        rest = [ef[j] for j in V if j not in (J["NSR"], J["SB"])]
        vals = [np.mean(er), np.mean(list(ef.values())), br, ef.get(J["NSR"], np.nan), ef.get(J["SB"], np.nan),
                share, np.mean(rest)]
        out.append(dict(split=k, **dict(zip(list(rows), vals))))
        for (q, r), v in zip(rows.items(), vals):
            r.append(pct(v) if "%" in q else f(v))
    pd.DataFrame(out).to_csv(RES / "audit_calibration.csv", index=False)
    write("calibration", head, list(rows.values()),
          notes="Seed ensembles, Platt scaling per class fitted on the PTB-XL validation fold; ECE with 15 bins of equal "
                "width. NSR: sinus rhythm; SB: sinus bradycardia; – : fewer than 30 positive records. For SPH the share "
                "of NSR and SB is the frozen hypothesis H1, whose patient-bootstrap interval is 39.3 to 41.7% "
                "(Table 7).")


def label_conventions():
    cf = Calibrator(ens("ablation_experts", "val"), YV, 0.1)
    full = ptbxl_splits()
    from data import PTBXL_SPLITS
    y_all = np.vstack([full[k][2] for k in PTBXL_SPLITS])
    hr_all = np.concatenate([heart_rate(k, full[k][1]) for k in PTBXL_SPLITS])
    rows = []

    def cells(c, y, z=None):
        has = {cls: y[:, J[cls]].sum() > 0 for cls in ("NSR", "SB")}
        r = [pct(c["nsr_given_normal_rate"]) if has["NSR"] else DASH, pct(c["nsr_given_50_60"]) if has["NSR"] else DASH,
             pct(c["sb_given_50_60"]) if has["SB"] else DASH, pct(c["sb_given_below_50"]) if has["SB"] else DASH]
        for cls in ("NSR", "SB"):
            j = J[cls]
            if z is None or not (30 <= y[:, j].sum() < len(y)):
                r += [DASH, DASH]
            else:
                r += [f(roc_auc_score(y[:, j], z[:, j])), f(ece(y[:, j], cf.calibrated(z[:, j], j)))]
        return r
    rows.append([NAME["ptbxl_all"]] + cells(conventions(y_all, hr_all), y_all))
    for k in TEST:
        _, meta, y = S[k]
        c = conventions(y, heart_rate(k, meta))
        rows.append([NAME[k]] + cells(c, y, ens("ablation_experts", k)))
    write("label_conventions", ["Database", "NSR at<br>60–100 bpm", "NSR at<br>50–60 bpm", "SB at<br>50–60 bpm",
                                "SB below<br>50 bpm", "AUROC", "ECE", "AUROC", "ECE"], rows,
          groups=[[("", 1), ("Records carrying the label (%)", 4), ("NSR output", 2), ("SB output", 2)]],
          notes="Heart rate measured from the R peaks of lead II; records with a label of atrial fibrillation, atrial "
                "flutter or pacing are left out of the rate-conditional columns. Outputs: fusion seed ensemble, Platt "
                "scaling fitted on PTB-XL. bpm: beats per minute. – : class with fewer than 30 positive records or "
                "absent from the database.")


def conformal():
    sp = pd.read_csv(RES / "experiments" / "conformal_split.csv")
    sp = sp[(sp.arm == "fusion") & (sp.calibration == "B")].groupby("target").mean(numeric_only=True)
    cc = pd.read_csv(RESULTS / "ablation_experts" / "conformal_curve.csv")
    cc = cc[cc.classes == "all"]

    def at(method, space, tw, k, col, alpha=0.1):
        d = cc[(cc.method == method) & (cc.weight_space == space) & (cc.test_weight == tw) & (cc.split == k)]
        return d[np.isclose(d.alpha, alpha)][col].mean() if len(d) else np.nan

    def cov_at(method, space, tw, k, budget=BUDGET):
        """Class-macro positive coverage at a given share of two-label sets, interpolated along alpha."""
        d = cc[(cc.method == method) & (cc.weight_space == space) & (cc.test_weight == tw) & (cc.split == k)]
        if not len(d):
            return np.nan
        g = d.groupby("alpha")[["coverage_pos", "uncertain"]].mean().sort_values("uncertain")
        u, c = g.uncertain.to_numpy(), g.coverage_pos.to_numpy()
        if budget < u[0]:
            return np.inf  # even the largest alpha of the grid leaves more two-label sets than the budget
        return float(np.interp(budget, u, c))

    def need(method, space, tw, k, target=0.9):
        """Share of two-label sets at which the class-macro positive coverage reaches the target (interpolated)."""
        d = cc[(cc.method == method) & (cc.weight_space == space) & (cc.test_weight == tw) & (cc.split == k)]
        if not len(d):
            return np.nan
        g = d.groupby("alpha")[["coverage_pos", "uncertain"]].mean().sort_values("uncertain")
        cov, un = g.coverage_pos.to_numpy(), g.uncertain.to_numpy()
        if cov.max() < target:
            return np.inf
        i = int(np.argmax(cov >= target))
        if i == 0:
            return un[0]
        return un[i - 1] + (target - cov[i - 1]) * (un[i] - un[i - 1]) / (cov[i] - cov[i - 1])
    rows = []
    for k in TEST:
        r = sp.loc[k]
        nw = cov_at("mondrian", "none", "none", k)
        nu = cov_at("weighted", "union", "point", k)
        g = lambda v: DASH if np.isnan(v) else ("not attainable" if np.isinf(v) else f(v))
        rows.append([NAME[k], f(r.coverage_pos), f(r.coverage_neg), pct(r["uncertain"]), pct(r["empty"]),
                     f"{r.n_forced:.0f} of {r.n_classes:.0f}" if r.n_forced % 1 == 0 else f"{r.n_forced:.1f} of {r.n_classes:.0f}",
                     f(at("weighted", "union", "point", k, "coverage_pos")),
                     pct(at("weighted", "union", "point", k, "uncertain")), g(nw), g(nu)])
    write("conformal", ["Test set", "$\\mathrm{Cov}^{+}$", "$\\mathrm{Cov}^{-}$", "Two-label<br>(%)", "Empty<br>(%)", "Forced<br>classes",
                        "$\\mathrm{Cov}^{+}$", "Two-label<br>(%)", "Mondrian", "Weighted"], rows,
          groups=[[("", 1), ("Mondrian sets, calibration half of the validation fold", 5),
                   ("Weighted Mondrian, union", 2), ("$\\mathrm{Cov}^{+}$ at 20% two-label sets", 2)]],
          notes="Fusion scores, miscoverage α = 0.1, class-macro means. Mondrian sets: meta-model fitted on one half of "
                "the PTB-XL validation fold, Platt scaling and label-conditional quantiles on the other half, split by "
                "patient; means over five random splits. $\\mathrm{Cov}^{+}$, $\\mathrm{Cov}^{-}$: coverage of the positive and of the negative "
                "records. Two-label: sets {0, 1}. Forced classes: classes whose calibration half has too few positive "
                "records for a finite quantile, so that label 1 is never excluded. Weighted Mondrian: quantiles "
                "weighted by an estimated density ratio, union of the embedding and the feature space, whole "
                "validation fold with cross-fitted fusion outputs. Last two columns: positive coverage when 20% of the "
                "sets hold both labels, interpolated along α from 0.02 to 0.30 with the whole validation fold; not "
                "attainable: even α = 0.30 leaves more two-label sets. The weighted rule needs the unlabelled target records and was "
                "not part of the frozen SPH protocol (–).")


def local():
    d = pd.read_csv(RESULTS / "ablation_experts" / "local_learning_matched.csv")
    name = {"none": "No adaptation", "platt": "Platt scaling, refitted", "knn": "Local kNN read-out",
            "memory": "Fusion logit + local kNN read-out", "linear": "Logistic head on fusion logit and embedding",
            "lgbm": "LightGBM on fusion logit and embedding"}
    ns = [100, 200, 500, 1000, 2000]
    rows = []
    for m in name:
        r = [name[m]]
        for n in ns:
            x = d[(d.method == m) & (d.n == n)]
            g = x.groupby(["seed", "rep"])[["auroc", "ece"]].mean()  # pooled over databases per run
            r.append(f"{g.auroc.mean():.3f}")
        for n in (200, 1000):
            x = d[(d.method == m) & (d.n == n)]
            r.append(f"{x.ece.mean():.3f}")
        for n in (1000, 2000):
            x = d[(d.method == m) & (d.n == n)]
            r.append(f"{x.coverage_pos.mean():.2f} / {100 * x.uncertain.mean():.0f}")
        rows.append(r)
    write("local", ["Use of the local sample"] + [f"{n:,}".replace(",", " ") for n in ns] + ["200", "1 000"]
          + ["1 000", "2 000"], rows,
          groups=[[("", 1), ("Macro AUROC, by size of the labelled sample", 5), ("Macro ECE", 2),
                   ("$\\mathrm{Cov}^{+}$ / two-label (%)", 2)]],
          notes="Labelled records drawn at random from one reused external database; metrics on the remaining records "
                "of that database, mean over the five databases, five seeds and three draws. Fusion model, embedding "
                "and features unchanged. Every learned method had a grid of three settings (inverse penalty, number "
                "of neighbours or number of leaves) chosen by five-fold out-of-fold log-loss on the sample; the "
                "neighbour read-out was rebuilt inside each fold. Prediction sets: Mondrian quantiles at α = 0.1 from "
                "the out-of-fold scores of the sample. A size was used where it was less than half of the "
                "database. Per-database values in Table S4.")


def s_local_db():
    d = pd.read_csv(RESULTS / "ablation_experts" / "local_learning_matched.csv")
    rows = []
    for k in REUSED:
        rows.append(NAME[k])
        for m, lab in [("none", "No adaptation"), ("platt", "Platt"), ("memory", "Logit + kNN"),
                       ("linear", "Logistic head"), ("lgbm", "LightGBM")]:
            r = [lab]
            for n in (200, 1000):
                x = d[(d.method == m) & (d.n == n) & (d.split == k)]
                if not len(x):
                    r += [DASH] * 3
                    continue
                lo, hi = np.percentile(x.auroc, [2.5, 97.5])
                r += [f(x.auroc.mean()), ci(lo, hi), f(x.ece.mean())]
            rows.append(r)
    write("s_local_db", ["Method", "AUROC", "Range of runs", "ECE", "AUROC", "Range of runs", "ECE"], rows,
          groups=[[("", 1), ("200 labelled records", 3), ("1 000 labelled records", 3)]],
          notes="Mean over five seeds and three draws; range of runs: 2.5th to 97.5th percentile of the 15 runs, "
                "which joins the variation of the draw of the sample and of the seed.")


def sph_tests():
    h = json.load(open(RES / "sph_confirmation.json"))
    lab = {"H1": "Share of NSR and SB in the summed class-wise ECE > 0.40",
           "H2": "Mondrian positive coverage at α = 0.1 < 0.85",
           "H3": "Local Platt scaling on 500 records lowers macro ECE by > 30%",
           "H4": "Fusion minus ResNet1D macro AUROC > 0"}
    rows = []
    for k, t in lab.items():
        x = h[k]
        pc = k in ("H1", "H3")
        est = pct(x["estimate"]) + " %" if pc else (f"{x['estimate']:+.4f}" if k == "H4" else f(x["estimate"]))
        iv = (f"{100 * x['lo']:.1f} to {100 * x['hi']:.1f} %" if pc else
              ci(x["lo"], x["hi"], 4, True) if k == "H4" else ci(x["lo"], x["hi"]))
        p = "< 0.001" if x["p_holm"] < 0.001 else f"{x['p_holm']:.3f}"
        rows.append([k, t, est.replace("-", "−"), iv, p, "confirmed" if x["confirmed"] else "not confirmed"])
    write("sph_tests", ["", "Frozen hypothesis", "Estimate", "95% interval", "Holm p", "Verdict"], rows,
          align=["l", "l", "r", "r", "r", "l"],
          notes="SPH, 25 770 records of 24 666 patients, 18 classes. Hypotheses, label mapping and analysis code were "
                "frozen with time stamps and SHA-256 hashes before the SPH labels were read. Fusion seed ensemble; "
                "percentile bootstrap with 2 000 resamples of patients; one-sided p, Holm-adjusted over the four "
                "tests. H3: 25 draws of 500 records by patient, evaluated on the remaining patients.")


def s_sensitivity():
    rows = []
    cs = pd.read_csv(RES / "cluster_sensitivity.csv")
    rows.append("Record dependence: width of the 95% interval relative to the record bootstrap")
    lab = {"patient": "Patients (PTB-XL test, SPH)", "similarity_m2": "Similarity clusters of up to 2 records",
           "similarity_m4": "Similarity clusters of up to 4 records"}
    for sch, l in lab.items():
        x = cs[cs.scheme == sch]
        r = [l]
        for q in ("auroc", "auroc_diff", "ece", "coverage_pos"):
            y = x[x.quantity == q].width_ratio
            r.append(f"{y.min():.2f}–{y.max():.2f}")
        rows.append(r)
    rows += [None, "Label mapping: range over the five reused databases of the change from the given mapping"]
    ms = pd.read_csv(RES / "mapping_sensitivity.csv")
    base = ms[ms.mapping == "given"].set_index("target")
    lab = {"afl_as_af": "Ningbo flutter code read as fibrillation", "merged_af": "Fibrillation and flutter merged",
           "drop_afl": "Flutter not evaluated", "sparse_out": "Sparsely coded classes left out"}
    for m, l in lab.items():
        x = ms[ms.mapping == m].set_index("target")
        r = [l]
        for q in ("auroc", "auroc", "ece", "coverage_pos"):
            dlt = x[q] - base[q]
            r.append(f"{dlt.min():+.3f} to {dlt.max():+.3f}".replace("-", "−"))
        r[2] = DASH
        rows.append(r)
    rows += [None, "Six classes evaluable in every test set (IAVB, RBBB, LBBB, PAC, PVC, STD), range over the seven sets"]
    cc = pd.read_csv(RES / "common_classes.csv").pivot_table(index="target", columns="arm",
                                                                     values=["auroc", "ece", "coverage_pos"])
    dd = cc["auroc"]["ablation_experts"] - cc["auroc"]["resnet1d"]
    rows.append(["Fusion", f"{cc['auroc']['ablation_experts'].min():.3f}–{cc['auroc']['ablation_experts'].max():.3f}",
                 f"{dd.min():+.3f} to {dd.max():+.3f}".replace("-", "−"),
                 f"{cc['ece']['ablation_experts'].min():.3f}–{cc['ece']['ablation_experts'].max():.3f}",
                 f"{cc['coverage_pos']['ablation_experts'].min():.2f}–{cc['coverage_pos']['ablation_experts'].max():.2f}"])
    write("s_sensitivity", ["Analysis", "Macro AUROC", "Fusion − ResNet1D", "Macro ECE", "$\\mathrm{Cov}^{+}$"], rows,
          notes="Fusion seed ensemble. Similarity clusters: within strata of sex and five-year age band, the records "
                "most alike in the ResNet1D embedding are joined into clusters of at most m records, a pessimistic "
                "stand-in for patients in databases without patient identifiers; 1 000 bootstrap resamples. Sparsely "
                "coded: prevalence below one fifth of the median prevalence of the class across the databases. For the "
                "common classes the first column is the macro AUROC and $\\mathrm{Cov}^{+}$ the Mondrian positive coverage with the "
                "whole validation fold.")


def s_counts():
    cols = ["val"] + TEST
    rows = []
    for j, c in enumerate(CLASSES):
        rows.append([c] + [f"{int(S[k][2][:, j].sum()):,}".replace(",", " ") for k in cols])
    write("s_counts", ["Class", "PTB-XL validation"] + [NAME[k] for k in TEST], rows,
          notes="Positive records per class after the removal of duplicates. NSIVCB and PR have no counterpart in the "
                "SPH statements and are not evaluated there; SPH sinus rhythm is derived by the frozen rule.")


ALL = ["s_counts", "databases", "auroc", "calibration", "label_conventions", "conformal", "local", "sph_tests", "s_local_db",
       "s_sensitivity"]

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        globals()[name]()
