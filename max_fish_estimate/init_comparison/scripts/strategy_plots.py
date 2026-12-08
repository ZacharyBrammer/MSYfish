"""Plots for the fishing-rate survey and the search-strategy Monte Carlo."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

survey, mc, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
BLUE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#bdbdbd", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": TEXT,
})

# ---- survey: survival odds and run time at each fishing rate ----
d = pd.read_csv(survey)
d = d[d.fishPct <= 30]
g = d.groupby(["species", "fishPct"]).agg(surv=("collapsed", lambda c: 100 * (1 - c.mean())), sec=("seconds", "median")).reset_index()
species = sorted(g.species.unique())
fig, axes = plt.subplots(2, len(species), figsize=(2.6 * len(species), 5.2), sharex=True, sharey="row")
for j, sp in enumerate(species):
    s = g[g.species == sp]
    a, b = axes[0, j], axes[1, j]
    a.bar(s.fishPct, s.surv, 0.8, color=BLUE)
    a.set_title(sp.replace("_", " "), fontstyle="italic", fontsize=9, loc="left")
    b.bar(s.fishPct, s.sec, 0.8, color=GRAY)
    b.set_yscale("log")
    b.set_xlabel("Fishing rate (%)")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
axes[0, 0].set_ylabel("Runs surviving (%)")
axes[1, 0].set_ylabel("Seconds per run (median)")
axes[1, 0].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
fig.suptitle("Survival and cost of one max-fishing test at each fishing rate (5 runs per rate, fixed recruitment rate)\n"
             "Low rates almost always survive and are by far the slowest to simulate", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{outdir}/6_survey_survival_and_cost.png")
plt.close(fig)

# ---- Monte Carlo: strategy time and estimate ----
r = pd.read_csv(mc)
names = {
    "linear": "1% steps from 0% (original)",
    "linear1": "1% steps from 1%",
    "gallop": "Double from 1%, then bisect",
    "coarse5_fine1": "5% steps, then 1% steps",
    "bisect_0_100": "Bisect 0–100%",
    "bisect_0_64": "Bisect 0–64%",
    "gallop_start4_x2": "Double from 4%, then bisect",
    "gallop_start8_x2": "Double from 8%, then bisect (chosen)",
}
r = r[r.strategy.isin(names)]
per = r.groupby(["strategy", "species"]).agg(cost=("cost", "mean"), est=("est", "mean")).reset_index()
lin = per[per.strategy == "linear"].set_index("species")
per["est_diff"] = per.est - per.species.map(lin.est)
summ = per.groupby("strategy").agg(cost=("cost", "mean"), est_diff=("est_diff", "mean")).sort_values("cost", ascending=False)
fig, ax = plt.subplots(figsize=(9, 4.2))
y = np.arange(len(summ))
colors = [BLUE if s == "gallop_start8_x2" else GRAY for s in summ.index]
ax.barh(y, summ.cost, 0.65, color=colors)
for i, (s, row) in enumerate(summ.iterrows()):
    ax.text(row.cost + 5, i, f"{row.cost:.0f} s   ({summ.cost.max() / row.cost:.1f}× faster, estimate {row.est_diff:+.1f} pts)"
            if s != "linear" else f"{row.cost:.0f} s", va="center", fontsize=8.5, color=TEXT)
ax.set_yticks(y, [names[s] for s in summ.index])
ax.set_xlabel("Mean seconds per max-fishing search (simulated from survey, averaged over 6 species)")
ax.set_xlim(0, summ.cost.max() * 1.55)
ax.grid(axis="y", visible=False)
ax.set_title("Search strategies for the max fishing rate", loc="left", fontsize=11)
fig.savefig(f"{outdir}/7_search_strategies.png")
plt.close(fig)
print(summ.round(2).to_string())
