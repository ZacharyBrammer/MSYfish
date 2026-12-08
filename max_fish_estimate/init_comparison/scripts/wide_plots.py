"""Plots for the wider species comparison (original code vs new search + recruitVar fix + retry)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

csv_path, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
d = pd.read_csv(csv_path)
d["timedOut"] = d.timedOut.astype(bool)
ORDER = ["original", "fixed+retry"]
LABEL = {"original": "Original code", "fixed+retry": "New search + fix + retry"}
COLOR = {"original": "#8c8c8c", "fixed+retry": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": TEXT,
})
n_sp = d.species.nunique()
ok = d[~d.timedOut].copy()
ok["pct"] = (ok.maxfish * 100).round().astype(int)

# ---- 13. distribution of max fishing rates ----
top = int(ok.pct.max()) + 1
fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, sharey=True)
for ax, c in zip(axes, ORDER):
    v = ok[ok.config == c].pct
    share = 100 * np.bincount(v, minlength=top + 1) / len(v)
    ax.bar(np.arange(len(share)), share, 0.8, color=COLOR[c])
    ax.axvline(v.median(), color=TEXT, linewidth=1.5)
    ax.text(v.median() + 0.4, 0, f" median {v.median():.0f}%", fontsize=8, va="bottom", color=TEXT, transform=ax.get_xaxis_transform())
    to = int(d[(d.config == c)].timedOut.sum())
    ax.text(0.995, 0.92, f"{LABEL[c]}   ·   0%: {100 * (v == 0).mean():.0f}%   ≤3%: {100 * (v <= 3).mean():.0f}%"
            + (f"   ·   {to} timed out" if to else ""), transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
axes[-1].set_xlabel("Max fishing rate found (%)")
axes[0].set_ylabel("Share of initializations")
fig.suptitle(f"Wider check: where the max fishing rates fall ({n_sp} more species × 3 runs each)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{outdir}/13_wide_maxfish_distribution.png")
plt.close(fig)

# ---- 14. per species median max rate, original vs new ----
med = ok.pivot_table(index="species", columns="config", values="pct", aggfunc="median").reindex(columns=ORDER)
zero = ok.pivot_table(index="species", columns="config", values="pct", aggfunc=lambda s: (s == 0).sum()).reindex(columns=ORDER)
med = med.sort_values("fixed+retry")
fig, ax = plt.subplots(figsize=(8.5, 0.27 * len(med) + 1.6))
y = np.arange(len(med))
ax.hlines(y, med["original"], med["fixed+retry"], color=GRID, linewidth=2, zorder=1)
ax.scatter(med["original"], y, s=70, facecolor="white", edgecolor=COLOR["original"], linewidth=1.8, zorder=3, label=LABEL["original"])
ax.scatter(med["fixed+retry"], y, s=26, color=COLOR["fixed+retry"], zorder=4, label=LABEL["fixed+retry"])
tos = d[d.timedOut].groupby(["species", "config"]).size().unstack().reindex(columns=ORDER).fillna(0)
for yi, sp in enumerate(med.index):
    zo = zero.loc[sp, "original"]
    notes = []
    if zo and not np.isnan(zo):
        notes.append(f"{int(zo)} at 0%")
    if sp in tos.index and tos.loc[sp, "original"]:
        notes.append(f"{int(tos.loc[sp, 'original'])} timed out")
    if notes:
        ax.text(-0.6, yi, ", ".join(notes), ha="right", va="center", fontsize=6.5, color=TEXT2)
ax.set_yticks(y, med.index, fontstyle="italic", fontsize=8)
ax.set_xlim(-8.5, max(med.max()) + 3)
ax.set_xticks(range(0, int(max(med.max())) + 5, 5))
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.set_xlabel("Median max fishing rate over 3 runs\n(notes on left: original-code runs out of 3 that gave 0% or hit the 40 min cap)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", frameon=False)
ax.set_title(f"Median max fishing rate by species ({n_sp} species not in the main comparison)", loc="left", fontsize=11)
fig.savefig(f"{outdir}/14_wide_by_species.png")
plt.close(fig)

# ---- 15. time per initialization (timeouts counted as the 40 min cap: a lower bound) ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
rng = np.random.default_rng(0)
for i, c in enumerate(ORDER):
    s = d[d.config == c]
    mean_min = s.seconds.mean() / 60
    a1.bar(i, mean_min, 0.6, color=COLOR[c])
    to = int(s.timedOut.sum())
    a1.text(i, mean_min, f"{mean_min:.1f} min" + (f"{chr(10)}(≥, {to} hit the 40 min cap)" if to else ""), ha="center", va="bottom", fontsize=9)
    v = s.seconds.values / 60
    a2.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=10, alpha=0.6, color=COLOR[c], zorder=3)
    a2.hlines(np.median(v), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
    a2.text(i + 0.33, np.median(v), f"{np.median(v):.1f}", va="center", fontsize=8)
for ax in (a1, a2):
    ax.set_xticks(range(len(ORDER)), [LABEL[c] for c in ORDER])
    ax.grid(axis="x", visible=False)
a1.set_ylabel("Mean minutes per initialization")
a1.set_ylim(0, a1.get_ylim()[1] * 1.25)
a2.set_ylabel("Minutes per initialization (log scale)")
a2.set_yscale("log")
a2.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
a1.set_title("Wider check: initialization time (timed-out runs counted as 40 min)", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{outdir}/15_wide_time.png")
plt.close(fig)

summ = d.groupby("config").agg(runs=("seconds", "size"), timed_out=("timedOut", "sum"),
                               mean_min_lower_bound=("seconds", lambda s: round(s.mean() / 60, 2)),
                               median_min=("seconds", lambda s: round(s.median() / 60, 2))).join(
    ok.groupby("config").agg(zero_pct=("pct", lambda s: round(100 * (s == 0).mean(), 1)),
                             le3_pct=("pct", lambda s: round(100 * (s <= 3).mean(), 1)),
                             median_maxfish_pct=("pct", "median"),
                             retried=("passes", lambda p: int((p > 1).sum())))).reindex(ORDER)
summ.to_csv(f"{outdir}/wide_summary.csv")
print(summ.to_string())
