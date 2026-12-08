"""Sustainability check: do populations actually survive a normal simulation at the reported max fishing rate?

Rebuilds each initialization from the benchmark (same seed -> same lenWtPower draw, same recruitment step) and runs
the model the way Simulator.simulate does (environ=True, recruitVar=0.5, btarget=0), 1 stock, 200 fished years
(+100 unfished spin-up, like the app's years+100), at:
  - 0% fishing (is the chosen recruitment rate stable with variability + environmental noise?)
  - the reported max fishing rate
Output rows: one per (initialization, rate, rep).
"""
import csv
import os
import sys
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = sys.argv[1]
src = open(os.path.join(REPO, "msy_stocks_rev14_connect.py")).read()
src = src.replace("    return slap\n", "    return slap, ii, popsize[1:ii+1].copy()\n")
mod = types.ModuleType("msy_traced")
exec(compile(src, "msy_traced", "exec"), mod.__dict__)

CONFIGS = os.environ.get("SUSTAIN_CONFIGS", "original,fixed+retry").split(",")
REPS = 3
YEARS = 200  # fished years; total run is YEARS + 100


def params(fd, idx, seed):
    np.random.seed(seed)  # bench.job seeds, then the first random draw is lenWtPower
    sp = "_".join(fd["scientific"][idx].split()[:2])
    A = np.array([fd["Lmean"][idx], fd["Lstd"][idx]])
    G = np.array([fd["Kmean"][idx], fd["Kstd"][idx]])
    b = fd["bmean"][idx] + np.random.randn() * fd["bstd"][idx] / 20
    a = 10 ** (fd["slope"][idx] * b + fd["inter"][idx])
    maxage = int(fd["max age"][idx])
    rmax = -1. * np.log10(maxage / G[0]) - 0.25
    rmin = -1. * np.log10(maxage / G[0]) - 4.75
    steps = np.logspace(rmin, rmax, 48)
    winf = a * A[0] ** b / 1000
    return dict(sp=sp, A=A, G=G, a=a, b=b, maxage=maxage, minsize=0.2 * winf, bg=np.floor(1e5 * winf ** 1.2), steps=steps)


def job(row, kind, rep):
    warnings.filterwarnings("ignore")
    fd = pd.read_excel(os.path.join(REPO, "fish_growth_data2.xlsx"))
    p = params(fd, int(row["idx"]), int(row["seed"]))
    np.random.seed(int.from_bytes(os.urandom(4), "little"))
    pct = 0.0 if kind == "unfished" else float(row["maxfish"]) * 100
    t = time.time()
    slap, years, pop = mod.compute_pop_msy(
        outdir="x/", fishingRates=np.zeros([1]) + pct / 100, nstocks=1, species=p["sp"], asympLen=p["A"],
        growthCoef=p["G"], lenWtCoef=p["a"], lenWtPower=p["b"], maxage=p["maxage"], minsize=p["minsize"],
        reprodper=p["steps"][int(row["minrecIdx"])], backgroundRes=p["bg"], msave=False, iteration=0, btarget=0,
        rptest=False, environ=True, recruitVar=0.5, conn_matrix=np.array(None), rotation=0, nyr=YEARS + 100,
        sizes=False, minCatch=0, maxCatch=None, temperature=np.array(None), massChance=None, massMort=None, nfished=1)
    pre = float(pop[89:99].mean()) if len(pop) >= 99 else float("nan")
    end = float(pop[-10:].mean()) if not slap else 0.0
    return dict(species=row["species"], config=row["config"], rep_init=int(row["rep"]), seed=int(row["seed"]),
                minrecIdx=int(row["minrecIdx"]), maxfish=float(row["maxfish"]), test=kind, fishPct=pct, rep=rep,
                survived=not slap, years=int(years), prePop=round(pre, 1), endPop=round(end, 1),
                seconds=round(time.time() - t, 1))


if __name__ == "__main__":
    d = pd.read_csv(sys.argv[2])
    d = d[d.config.isin(CONFIGS)]
    out = sys.argv[3]
    workers = int(os.environ.get("WORKERS", "22"))
    rows = d.to_dict("records")
    tests = os.environ.get("SUSTAIN_TESTS", "max,unfished").split(",")
    jobs = [(r, k, rep) for rep in range(REPS) for k in tests for r in rows]
    with ProcessPoolExecutor(workers) as ex, open(out, "w", newline="") as f:
        futs = [ex.submit(job, *j) for j in jobs]
        w = None
        for n, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            if w is None:
                w = csv.DictWriter(f, fieldnames=r.keys())
                w.writeheader()
            w.writerow(r)
            f.flush()
            print(f"{n}/{len(futs)}", flush=True)
