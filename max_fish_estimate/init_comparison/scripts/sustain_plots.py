"""Plots for the sustainability check (normal simulations at 0% and at the reported max fishing rate)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

outdir = sys.argv[-1]
d = pd.concat([pd.read_csv(p) for p in sys.argv[1:-1]])
os.makedirs(outdir, exist_ok=True)

LABEL = {"original": "Original code", "override": "New search only", "fixed+retry": "New search + fix + retry"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
COLOR = {"original": GRAY, "override": BLUE, "fixed+retry": ORANGE}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": TEXT,
})

# ---- 11. summary ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [2, 3]})
u = d[d.test == "unfished"]
cu = [c for c in LABEL if c in set(u.config)]
for i, c in enumerate(cu):
    v = u[u.config == c].survived
    a1.bar(i, 100 * v.mean(), 0.6, color=COLOR[c])
    a1.text(i, 100 * v.mean() + 1.5, f"{100 * v.mean():.0f}%\n(n={len(v)})", ha="center", va="bottom", fontsize=9)
a1.set_xticks(range(len(cu)), [LABEL[c].replace(" + ", "\n+ ") for c in cu])
a1.set_title("Unfished: does the chosen recruitment\nrate hold up?", loc="left", fontsize=11)
m = d[(d.test == "max") & (d.maxfish > 0)]
cm = [c for c in LABEL if c in set(m.config)]
for i, c in enumerate(cm):
    v = m[m.config == c]
    a2.bar(i, 100 * v.survived.mean(), 0.6, color=COLOR[c])
    a2.text(i, 100 * v.survived.mean() + 1.5,
            f"{100 * v.survived.mean():.0f}%\n(median max {100 * v.maxfish.median():.0f}%, n={len(v)})",
            ha="center", va="bottom", fontsize=9)
a2.set_xticks(range(len(cm)), [LABEL[c].replace(" + ", "\n+ ") for c in cm])
a2.set_title("At the reported max fishing rate (reported max > 0% only)", loc="left", fontsize=11)
for ax in (a1, a2):
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", visible=False)
a1.set_ylabel("Simulations where the population survived")
fig.suptitle("Sustainability check: normal 300-year simulations (environmental noise on, recruitVar 0.5), 3 per initialization",
             x=0.01, ha="left", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(f"{outdir}/11_sustainability.png")
plt.close(fig)

# ---- 12. unfished survival by species ----
uu = u.groupby(["species", "config"]).survived.mean().unstack() * 100
uu = uu.sort_values(cu[0])
fig, ax = plt.subplots(figsize=(8, 0.5 * len(uu) + 1.4))
h = 0.38
for j, c in enumerate(cu):
    ax.barh(np.arange(len(uu)) + (j - 0.5) * h, uu[c], h * 0.9, color=COLOR[c], label=LABEL[c])
ax.set_yticks(range(len(uu)), uu.index, fontstyle="italic")
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.set_xlabel("Unfished simulations where the population survived (30 per species per config)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
ax.set_title("Does the chosen recruitment rate survive unfished? By species", loc="left", fontsize=11, pad=24)
fig.savefig(f"{outdir}/12_unfished_survival_by_species.png")
plt.close(fig)
print(uu.round(0).to_string())
