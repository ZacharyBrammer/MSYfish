"""Survey survival probability and cost of a fishing test at each fishing rate, per species, at a fixed minrec.

Stage 1: per species, draw parameters with a fixed seed and run the recruitVar=0 recruitment search to get minrec.
Stage 2: run the max-fishing test (recruitVar=0.5, nfished=1) REPS times at each rate in RATES.
Output rows: species, minrecIdx, fishPct, rep, collapsed, years, meanPop, seconds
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

SPECIES = [82, 84, 50, 18, 70, 58]
RATES = list(range(0, 26)) + [30, 35, 40, 50, 65, 80, 100]
REPS = 5


def params(idx):
    rng = np.random.default_rng(1000 + idx)  # fixed per species
    fd = pd.read_excel(os.path.join(REPO, "fish_growth_data2.xlsx"))
    sp = "_".join(fd["scientific"][idx].split()[:2])
    A = np.array([fd["Lmean"][idx], fd["Lstd"][idx]])
    G = np.array([fd["Kmean"][idx], fd["Kstd"][idx]])
    b = fd["bmean"][idx] + rng.standard_normal() * fd["bstd"][idx] / 20
    a = 10 ** (fd["slope"][idx] * b + fd["inter"][idx])
    maxage = int(fd["max age"][idx])
    rmax = -np.log10(maxage / G[0]) - 0.25
    steps = np.logspace(rmax - 4.5, rmax, 48)
    winf = a * A[0] ** b / 1000
    return dict(sp=sp, A=A, G=G, a=a, b=b, maxage=maxage, minsize=0.2 * winf, bg=np.floor(1e5 * winf ** 1.2), steps=steps)


def run(p, fr, rp, rv, nf):
    t = time.time()
    slap, years, pop = mod.compute_pop_msy(
        outdir="x/", fishingRates=np.zeros([1]) + fr, nstocks=1, species=p["sp"], asympLen=p["A"], growthCoef=p["G"],
        lenWtCoef=p["a"], lenWtPower=p["b"], maxage=p["maxage"], minsize=p["minsize"], reprodper=rp, backgroundRes=p["bg"],
        msave=False, iteration=0, btarget=1, rptest=True, environ=False, recruitVar=rv, conn_matrix=np.array(None),
        rotation=0, nyr=0, sizes=False, minCatch=0, maxCatch=None, temperature=np.array(None), massChance=None,
        massMort=None, nfished=nf)
    return slap, years, float(pop.mean()), time.time() - t


def seed():
    np.random.seed(int.from_bytes(os.urandom(4), "little"))


def recruit(idx):
    warnings.filterwarnings("ignore")
    seed()
    p = params(idx)
    ri = 0
    while ri < 47 and run(p, 0.0, p["steps"][ri], 0.0, 0)[0]:
        ri += 1
    return idx, ri


def fishtest(idx, ri, pct, rep):
    warnings.filterwarnings("ignore")
    seed()
    p = params(idx)
    slap, years, meanPop, sec = run(p, pct / 100, p["steps"][ri], 0.5, 1)
    return dict(species=p["sp"], idx=idx, minrecIdx=ri, fishPct=pct, rep=rep, collapsed=slap, years=years,
                meanPop=round(meanPop), seconds=round(sec, 2))


if __name__ == "__main__":
    out = sys.argv[2]
    workers = int(os.environ.get("WORKERS", "20"))
    with ProcessPoolExecutor(workers) as ex:
        minrec = dict(ex.map(recruit, SPECIES))
        print("minrec idx:", minrec, flush=True)
        futs = [ex.submit(fishtest, i, minrec[i], pct, r) for r in range(REPS) for pct in RATES for i in SPECIES]
        with open(out, "w", newline="") as f:
            w = None
            for n, fu in enumerate(as_completed(futs), 1):
                row = fu.result()
                if w is None:
                    w = csv.DictWriter(f, fieldnames=row.keys())
                    w.writeheader()
                w.writerow(row)
                f.flush()
                if n % 50 == 0:
                    print(f"{n}/{len(futs)}", flush=True)
    print("done", flush=True)
