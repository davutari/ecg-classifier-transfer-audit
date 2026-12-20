"""Shared output helpers of audit_tables.py and audit_figures.py: Markdown tables in manuscript/tables/, figure style
and saving in manuscript/figures/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import ROOT

TABLES = ROOT / "manuscript" / "tables"
FIGURES = ROOT / "manuscript" / "figures"
DASH = "–"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, RED, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#d5d4cd"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4.5,
                     "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def f(x, d=3):
    return DASH if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write(name, header, rows, align=None, groups=None, notes=""):
    """rows: lists of cells; None = horizontal rule; a string = block title row (italic, first column)."""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = {"l": ":--", "r": "--:", "c": ":-:"}
    lines = []
    for g in groups or []:
        lines.append("|~ " + " | ".join(f"{t} {{{n}}}" if n > 1 else t for t, n in g) + " |")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(sep[a] for a in align) + "|")
    for r in rows:
        if r is None:
            lines.append("|" + "|".join(["---"] * len(header)) + "|")
        elif isinstance(r, str):
            lines.append(f"| *{r}* |" + " |" * (len(header) - 1))
        else:
            lines.append("| " + " | ".join(str(c) for c in r) + " |")
    if notes:
        lines += ["", notes]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"--- {name}.md")
    print("\n".join(lines))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{name} written")


def edge_ticks(ax):
    """Align the outer x tick labels inwards so that the labels of neighbouring panels do not collide."""
    labels = ax.get_xticklabels()
    if len(labels) >= 2:
        labels[0].set_ha("left")
        labels[-1].set_ha("right")


def target(ax, y=0.9, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(y, color=INK, ls=(0, (4, 3)), lw=0.8, zorder=1.5)


def reliability(y, p, n_bins=10, min_count=50):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= min_count:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)
