"""Data figures of the transfer-audit manuscript (fusion model), written to manuscript/figures/.
  fig2_reliability   reliability of the Platt-calibrated fusion probabilities, with and without NSR and SB
  fig3_efficiency    positive coverage against the share of two-label sets along alpha, Mondrian vs weighted union
  fig4_local         macro AUROC and ECE against the size of the labelled local sample
Usage: ECG_CONFIRMATION=1 python audit_figures.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from data import RESULTS, eval_sets
from evaluate import Calibrator
from report import AQUA, AXIS, BLUE, INK, INK2, MUTED, ORANGE, edge_ticks, reliability, save, target
from labels import CLASSES

LABEL = {"ptbxl_test": "PTB-XL test", "ningbo": "Ningbo", "chapman_shaoxing": "Chapman–Shaoxing",
         "georgia": "Georgia", "cpsc_2018": "CPSC 2018", "cpsc_2018_extra": "CPSC-Extra", "sph": "SPH"}
EXT = ["ningbo", "chapman_shaoxing", "georgia", "cpsc_2018", "cpsc_2018_extra", "sph"]
REUSED = EXT[:5]


def ens(arm, k):
    return np.mean([np.load(p / f"{k}_logit.npy") for p in sorted((RESULTS / arm).glob("seed*"))
                    if (p / f"{k}_logit.npy").exists()], 0)


def fig2(min_pos=30):
    S = eval_sets()
    cal = Calibrator(ens("ablation_experts", "val"), S["val"][2], 0.1)
    rhythm = (CLASSES.index("NSR"), CLASSES.index("SB"))

    def curve(k, skip=()):
        y, z = S[k][2], ens("ablation_experts", k)
        v = [j for j in range(y.shape[1]) if min_pos <= y[:, j].sum() < len(y) and j not in skip]
        return reliability(np.concatenate([y[:, j] for j in v]),
                           np.concatenate([cal.calibrated(z[:, j], j) for j in v]))
    ref = curve("ptbxl_test")
    fig, axes = plt.subplots(1, len(EXT), figsize=(7.2, 1.75), sharey=True, sharex=True)
    for ax, k in zip(axes, EXT):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8, zorder=1)
        ax.plot(*ref, "-", color=MUTED, lw=1.2, marker="s", ms=3)
        ax.plot(*curve(k), "-", color=BLUE, marker="o")
        ax.plot(*curve(k, rhythm), "-", color=ORANGE, marker="^")
        ax.set_title(LABEL[k], fontsize=7.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed frequency")
    fig.supxlabel("Predicted probability", fontsize=8, color=INK2, y=-0.04)
    handles = [Line2D([], [], color=BLUE, marker="o", label="All evaluable classes"),
               Line2D([], [], color=ORANGE, marker="^", label="Without sinus rhythm and sinus bradycardia"),
               Line2D([], [], color=MUTED, marker="s", ms=3, lw=1.2, label="PTB-XL test fold")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.26))
    save(fig, "fig2_reliability")


def fig3():
    c = pd.read_csv(RESULTS / "ablation_experts" / "conformal_curve.csv")
    c = c[(c.classes == "all") & (c.test_weight != "mean")]
    rules = {("mondrian", "none"): ("Mondrian", INK2, "s"), ("weighted", "union"): ("Weighted Mondrian, union", AQUA, "D")}
    fig, axes = plt.subplots(1, len(REUSED), figsize=(7.2, 1.95), sharex=True, sharey=True)
    for ax, k in zip(axes, REUSED):
        for (m, sp), (name, color, mk) in rules.items():
            g = c[(c.method == m) & (c.weight_space == sp) & (c.split == k)].groupby("alpha")[
                ["coverage_pos", "uncertain"]].mean().reset_index().sort_values("alpha")
            ax.plot(g.uncertain, g.coverage_pos, "-", color=color, marker=mk, ms=3.2, lw=1.3)
            n = g[np.isclose(g.alpha, 0.1)]
            ax.plot(n.uncertain, n.coverage_pos, marker=mk, color=color, ms=7, markeredgewidth=1.0, ls="none")
        target(ax)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0.5, 1.0)
        ax.set_xticks([0, 0.4, 0.8], ["0", "0.4", "0.8"])
        edge_ticks(ax)
        ax.set_title(LABEL[k], fontsize=7.5)
    axes[0].set_ylabel("Positive coverage")
    fig.supxlabel("Share of two-label sets {0, 1}", fontsize=8, color=INK2, y=-0.03)
    handles = [Line2D([], [], color=col, marker=mk, label=nm) for nm, col, mk in rules.values()] + \
              [Line2D([], [], color=INK, ls=(0, (4, 3)), lw=0.8, label="Target 0.90")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig3_efficiency")


def fig4():
    d = pd.read_csv(RESULTS / "ablation_experts" / "local_learning_matched.csv")
    meth = {"none": ("No adaptation", MUTED, "x"), "platt": ("Platt scaling", INK2, "s"),
            "memory": ("Fusion logit + local kNN", ORANGE, "^"), "linear": ("Logistic head", BLUE, "o"),
            "lgbm": ("LightGBM head", AQUA, "D")}
    g = d.groupby(["split", "method", "n"])[["auroc", "ece"]].mean()
    fig, axes = plt.subplots(2, len(REUSED), figsize=(7.2, 3.5), sharex=True, sharey="row")
    for r, (col, lab) in enumerate([("auroc", "Macro AUROC"), ("ece", "Macro ECE")]):
        for ax, k in zip(axes[r], REUSED):
            for m, (name, color, mk) in meth.items():
                v = g.loc[(k, m)]
                ax.plot(v.index, v[col], "-", color=color, marker=mk)
            ax.set_xscale("log")
            ax.set_xticks([100, 500, 2000], ["100", "500", "2000"])
            ax.minorticks_off()
            ax.set_xlim(80, 2500)
            edge_ticks(ax)
            if r == 0:
                ax.set_title(LABEL[k], fontsize=7.5)
        axes[r][0].set_ylabel(lab)
    handles = [Line2D([], [], color=c, marker=mk, label=n) for n, c, mk in meth.values()]
    fig.supxlabel("Labelled records of the target database", fontsize=8, color=INK2, y=0.01)
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07), columnspacing=1.0)
    fig.subplots_adjust(wspace=0.12, hspace=0.12)
    save(fig, "fig4_local")


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
