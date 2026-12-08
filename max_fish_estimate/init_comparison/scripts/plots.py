"""Plots for the initialization comparison (override/fixed recruitVar x retry on/off)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

csv_path, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
d = pd.read_csv(csv_path)

ORDER = ["original", "override", "override+retry", "fixed", "fixed+retry"]
LABELS = {
    "original": "Original code\n(1% steps)",
    "override": "New search\nonly",
    "override+retry": "New search\n+ retry",
    "fixed": "New search\n+ recruitVar fix",
    "fixed+retry": "New search + fix\n+ retry",
}
SHORT = {"original": "Original", "override": "Search only", "override+retry": "Search + retry",
         "fixed": "Search + fix", "fixed+retry": "Search + fix + retry"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
COLOR = {"original": GRAY, "override": BLUE, "override+retry": BLUE, "fixed": ORANGE, "fixed+retry": ORANGE}
HATCH = {"original": None, "override": "////", "override+retry": None, "fixed": "////", "fixed+retry": None}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": TEXT,
})

configs = [c for c in ORDER if c in set(d.config)]
d["zero"] = d.maxfish == 0
d["firstPassZero"] = d.firstMaxfishPct == 0  # 0% before any retry
n_species = d.species.nunique()
n_per = d.groupby("config").size()


def bar(ax, x, h, c, width, label=None):
    ax.bar(x, h, width, color=COLOR[c] if HATCH[c] is None else "white", edgecolor=COLOR[c],
           hatch=HATCH[c], linewidth=1.5, label=label)


# ---- 1. headline: % of initializations reporting 0% max fishing ----
fig, ax = plt.subplots(figsize=(9, 4.4))
rates = d.groupby("config").zero.mean().reindex(configs) * 100
for i, c in enumerate(configs):
    bar(ax, i, rates[c], c, 0.62)
    ax.text(i, rates[c] + 1, f"{rates[c]:.0f}%\n({d[d.config == c].zero.sum()} of {n_per[c]})", ha="center",
            va="bottom", color=TEXT, fontsize=9)
ax.set_xticks(range(len(configs)), [LABELS[c] for c in configs])
ax.set_ylabel("Initializations reporting 0% max fishing")
ax.set_ylim(0, max(rates.max() * 1.35, 10))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.grid(axis="x", visible=False)
ax.set_title(f"How often max fishing rate comes out 0%\n{n_species} species × {int(n_per.max() / n_species)} runs per configuration",
             loc="left", fontsize=11)
fig.text(0.01, -0.06, "Note: the new search never tests 0% and gets several chances at low rates, so it reports an exact 0% less often "
         "even when recruitment is marginal.\nCompare the full distribution of results (8_maxfish_distribution.png), not 0% alone.",
         fontsize=8, color=TEXT2, ha="left")
fig.savefig(f"{outdir}/1_zero_rate_overall.png")
plt.close(fig)

# ---- 2. per species 0% rate ----
sp_order = d[d.config == configs[0]].groupby("species").zero.mean().sort_values().index.tolist() \
    if configs[0] in set(d.config) else sorted(d.species.unique())
fig, ax = plt.subplots(figsize=(8, 0.55 * len(sp_order) + 1.6))
h = 0.8 / len(configs)
z = d.groupby(["species", "config"]).zero.mean().unstack() * 100
for j, c in enumerate(configs):
    y = np.arange(len(sp_order)) + (j - (len(configs) - 1) / 2) * h
    vals = z.reindex(sp_order)[c].values
    ax.barh(y, vals, h * 0.85, color=COLOR[c] if HATCH[c] is None else "white", edgecolor=COLOR[c], hatch=HATCH[c],
            linewidth=1.2, label=SHORT[c])
ax.set_yticks(range(len(sp_order)), sp_order, fontstyle="italic")
ax.invert_yaxis()
ax.set_xlim(0, 60)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.set_xlabel("Runs reporting 0% max fishing")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", frameon=False, reverse=True)
ax.set_title("0% results by species", loc="left", fontsize=11)
fig.savefig(f"{outdir}/2_zero_rate_by_species.png")
plt.close(fig)

# ---- 3. max fishing rate distributions by species (strip + median) ----
cols = 4
rows = int(np.ceil(len(sp_order) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.6 * rows), sharex=True)
rng = np.random.default_rng(0)
for ax, sp in zip(axes.flat, sp_order):
    s = d[d.species == sp]
    for i, c in enumerate(configs):
        v = s[s.config == c].maxfish.values * 100
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, facecolor=COLOR[c] if HATCH[c] is None else "white",
                   edgecolor=COLOR[c], linewidth=1.1, zorder=3)
        if len(v):
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
    ax.set_title(sp, fontstyle="italic", fontsize=9, loc="left")
    ax.set_xticks(range(len(configs)), [SHORT[c].replace(" + ", "\n+ ") for c in configs], fontsize=7)
    ax.set_ylim(-0.8, max(ax.get_ylim()[1], 3))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", visible=False)
for ax in axes.flat[len(sp_order):]:
    ax.axis("off")
fig.suptitle("Max fishing rate per run (dots), median (black line)\ngray = original code; blue = new search with old override, orange = new search + recruitVar fix; hollow = no retry",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{outdir}/3_maxfish_by_species.png")
plt.close(fig)

# ---- 4. cost: model runs and wall time per initialization ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
means = d.groupby("config").seconds.mean().reindex(configs) / 60
for i, c in enumerate(configs):
    bar(a1, i, means[c], c, 0.62)
    a1.text(i, means[c], f"{means[c]:.1f} min", ha="center", va="bottom", fontsize=9, color=TEXT)
a1.set_xticks(range(len(configs)), [LABELS[c] for c in configs], fontsize=8)
a1.set_ylabel("Mean minutes per initialization")
a1.grid(axis="x", visible=False)
a1.set_title("Initialization time: mean (left), every run with median line (right)", loc="left", fontsize=11)
for i, c in enumerate(configs):
    v = d[d.config == c].seconds.values / 60
    a2.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=10, alpha=0.6,
               facecolor=COLOR[c] if HATCH[c] is None else "white", edgecolor=COLOR[c], linewidth=0.9, zorder=3)
    a2.hlines(np.median(v), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
    a2.text(i + 0.33, np.median(v), f"{np.median(v):.1f}", va="center", fontsize=8, color=TEXT)
a2.set_xticks(range(len(configs)), [LABELS[c] for c in configs], fontsize=8)
a2.set_ylabel("Minutes per initialization (log scale)")
a2.set_yscale("log")
a2.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
a2.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(f"{outdir}/4_cost.png")
plt.close(fig)

# ---- 5. where the time goes: recruitment search vs max fishing search ----
if "recruitSeconds" in d:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    m = d.groupby("config")[["recruitSeconds", "fishSeconds"]].mean().reindex(configs) / 60
    for i, c in enumerate(configs):
        r, f = m.loc[c]
        ax.bar(i, r, 0.6, color=COLOR[c] if HATCH[c] is None else "white", edgecolor=COLOR[c], hatch=HATCH[c], linewidth=1.5)
        ax.bar(i, f, 0.6, bottom=r, color="#bdbdbd", edgecolor="white", linewidth=2)
        ax.text(i, r / 2, f"recruit\n{r:.1f}", ha="center", va="center", fontsize=8,
                color="white" if HATCH[c] is None else TEXT, bbox=None if HATCH[c] is None else dict(fc="white", ec="none", pad=1))
        ax.text(i, r + f / 2, f"fishing\n{f:.1f}", ha="center", va="center", fontsize=8, color=TEXT)
        ax.text(i, r + f, f"{r + f:.1f} min", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(configs)), [LABELS[c] for c in configs])
    ax.set_ylabel("Mean minutes per initialization")
    ax.grid(axis="x", visible=False)
    ax.set_title("Where initialization time goes: recruitment search vs max fishing search", loc="left", fontsize=11)
    fig.savefig(f"{outdir}/5_time_by_phase.png")
    plt.close(fig)

# ---- 8. where max fishing rates fall: distribution per configuration ----
pct = (d.maxfish * 100).round().astype(int)
top = int(pct.max()) + 1
fig, axes = plt.subplots(len(configs), 1, figsize=(9, 1.55 * len(configs) + 0.9), sharex=True, sharey=True)
for ax, c in zip(np.atleast_1d(axes), configs):
    v = pct[d.config == c]
    counts = np.bincount(v, minlength=top + 1)
    share = 100 * counts / len(v)
    ax.bar(np.arange(len(share)), share, 0.8, color=COLOR[c] if HATCH[c] is None else "white", edgecolor=COLOR[c],
           hatch=HATCH[c], linewidth=1.0)
    med = np.median(v)
    ax.axvline(med, color=TEXT, linewidth=1.5)
    ax.text(med + 0.4, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 1, f"median {med:.0f}%", fontsize=8, va="top", color=TEXT)
    ax.text(0.995, 0.92, f"{LABELS[c].replace(chr(10), ' ')}   ·   0%: {100 * (v == 0).mean():.0f}%   ≤3%: {100 * (v <= 3).mean():.0f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
for ax in np.atleast_1d(axes):
    ax.set_ylim(0, max(a.get_ylim()[1] for a in np.atleast_1d(axes)))
np.atleast_1d(axes)[-1].set_xlabel("Max fishing rate found (%)")
np.atleast_1d(axes)[len(configs) // 2].set_ylabel("Share of initializations")
fig.suptitle(f"Where the max fishing rates fall ({n_species} species × 10 runs per configuration)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{outdir}/8_maxfish_distribution.png")
plt.close(fig)

# ---- summary table ----
retried = d[d.config.str.contains("retry")]
summ = d.groupby("config").agg(
    runs=("zero", "size"),
    zero_pct=("zero", lambda s: round(100 * s.mean(), 1)),
    first_pass_zero_pct=("firstPassZero", lambda s: round(100 * s.mean(), 1)),
    median_maxfish_pct=("maxfish", lambda s: round(100 * s.median(), 1)),
    mean_maxfish_pct=("maxfish", lambda s: round(100 * s.mean(), 2)),
    retried_pct=("passes", lambda s: round(100 * (s > 1).mean(), 1)),
    median_model_runs=("modelRuns", "median"),
    median_minutes=("seconds", lambda s: round(s.median() / 60, 2)),
    p90_minutes=("seconds", lambda s: round(s.quantile(0.9) / 60, 2)),
    median_minrec_idx=("minrecIdx", "median"),
    **({"mean_recruit_min": ("recruitSeconds", lambda s: round(s.mean() / 60, 2)),
        "mean_fish_min": ("fishSeconds", lambda s: round(s.mean() / 60, 2))} if "recruitSeconds" in d else {}),
).reindex(configs)
summ.to_csv(f"{outdir}/summary.csv")
print(summ.to_string())
