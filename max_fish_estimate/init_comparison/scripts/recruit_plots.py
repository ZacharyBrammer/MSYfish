"""Plots of the recruitment rate (reprodper) each initialization ended up with."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

csv_path, repo, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
d = pd.read_csv(csv_path)
fd = pd.read_excel(os.path.join(repo, "fish_growth_data2.xlsx"))

ORDER = ["original", "override", "override+retry", "fixed", "fixed+retry"]
SHORT = {"original": "Original", "override": "Search\nonly", "override+retry": "Search\n+ retry",
         "fixed": "Search\n+ fix", "fixed+retry": "Search\n+ fix\n+ retry"}
LONG = {"original": "Original code", "override": "New search only", "override+retry": "New search + retry",
        "fixed": "New search + recruitVar fix", "fixed+retry": "New search + fix + retry"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
COLOR = {"original": GRAY, "override": BLUE, "override+retry": BLUE, "fixed": ORANGE, "fixed+retry": ORANGE}
FILLED = {"original": True, "override": False, "override+retry": True, "fixed": False, "fixed+retry": True}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": TEXT,
})


def grid_for(species):
    # same recruitment grid as Simulator.__init__ (depends only on max age and mean growth coefficient)
    i = fd.index[fd.scientific == species][0]
    maxage, k = int(fd["max age"][i]), fd["Kmean"][i]
    rmax = -1. * np.log10(maxage / k) - 0.25
    rmin = -1. * np.log10(maxage / k) - 4.75
    return np.logspace(rmin, rmax, 48)


grids = {sp: grid_for(sp) for sp in d.species.unique()}
d["reprodper"] = [grids[sp][i] for sp, i in zip(d.species, d.minrecIdx)]
step_ratio = grids[d.species.iloc[0]][1] / grids[d.species.iloc[0]][0]

# ---- 9. per species: which recruitment rate each run picked ----
sp_order = d.groupby("species").minrecIdx.median().sort_values().index.tolist()
cols = 4
rows = int(np.ceil(len(sp_order) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(3.7 * cols, 2.9 * rows))
for ax, sp in zip(axes.flat, sp_order):
    s = d[d.species == sp]
    lo, hi = s.minrecIdx.min(), s.minrecIdx.max()
    for x, c in enumerate(ORDER):
        idxs = s[s.config == c].minrecIdx.values
        for level in np.unique(idxs):
            n = int((idxs == level).sum())
            xs = x + (np.arange(n) - (n - 1) / 2) * 0.075
            ax.scatter(xs, [level] * n, s=16, facecolor=COLOR[c] if FILLED[c] else "white", edgecolor=COLOR[c],
                       linewidth=1.1, zorder=3)
    ticks = np.arange(lo, hi + 1)
    ax.set_yticks(ticks, [f"{grids[sp][t]:.2e}  (step {t})" for t in ticks], fontsize=7.5)
    ax.set_ylim(lo - 0.6, hi + 0.6)
    ax.set_xticks(range(len(ORDER)), [SHORT[c] for c in ORDER], fontsize=7)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_title(sp, fontstyle="italic", fontsize=9, loc="left")
for ax in axes.flat[len(sp_order):]:
    ax.axis("off")
fig.suptitle("Recruitment rate each initialization ended up with (one dot per run; 10 runs per configuration)\n"
             f"Gray = original code, blue = new search with old 0.5 override, orange = new search + recruitVar fix; hollow = no retry. "
             f"Each step is ×{step_ratio:.2f}.", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout()
fig.savefig(f"{outdir}/9_recruitment_by_species.png")
plt.close(fig)

# ---- 10. overall: steps above the original code's typical choice for that species ----
base = d[d.config == "original"].groupby("species").minrecIdx.median().round().astype(int)
d["shift"] = d.minrecIdx - d.species.map(base)
levels = sorted(d["shift"].unique())
shades = {-2: "#cce3fd", -1: "#9dc8f7", 0: "#bdbdbd", 1: "#f9b089", 2: "#d9541b", 3: "#9c3410"}
fig, ax = plt.subplots(figsize=(9.5, 4.2))
y = np.arange(len(ORDER))
left = np.zeros(len(ORDER))
for lv in levels:
    share = np.array([100 * (d[d.config == c]["shift"] == lv).mean() for c in ORDER])
    ax.barh(y, share, 0.62, left=left, color=shades.get(lv, "#555555"), edgecolor="white", linewidth=2,
            label=f"{lv:+d} step{'s' if abs(lv) != 1 else ''}" if lv else "same step")
    for yi, (l, w) in enumerate(zip(left, share)):
        if w >= 6:
            ax.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8.5, color=TEXT)
    left += share
retries = d.groupby("config").passes.apply(lambda p: (p > 1).sum()).reindex(ORDER)
ax.set_yticks(y, [f"{LONG[c]}" + (f"\n(retried in {retries[c]} of 120)" if "retry" in c else "") for c in ORDER])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.set_xlabel("Share of initializations")
ax.grid(axis="y", visible=False)
ax.legend(ncol=len(levels), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8.5)
ax.set_title(f"Recruitment rate picked, relative to the original code's usual pick for that species (each step ×{step_ratio:.2f})",
             loc="left", fontsize=10.5, pad=28)
fig.savefig(f"{outdir}/10_recruitment_shift.png")
plt.close(fig)

print(pd.crosstab(d.config, d["shift"]).reindex(ORDER).to_string())
