"""Headless benchmark of Simulator initialization (recruitment + max fishing search).

Configs:
  override   - recruitment search runs with recruitVar=0.5 (identical to the old hard-coded override)
  fixed      - recruitment search runs with recruitVar=0.0 (override removed)
  +retry     - if max fishing rate is 0, continue recruitment search from the next step up

All configs report the last *surviving* fishing rate (off-by-one fixed); fishStep is also recorded so
the old-style "collapsed even unfished" outcome can be recovered.
"""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

REPO = sys.argv[1]
sys.path.insert(0, REPO)
from msy_stocks_rev14_connect import compute_pop_msy  # noqa: E402

CONFIGS = {
    "original":       dict(recVar=0.5, retry=False, search="linear"),   # code on main (reporting off-by-one fixed)
    "override":       dict(recVar=0.5, retry=False, search="gallop"),   # new search only
    "override+retry": dict(recVar=0.5, retry=True, search="gallop"),
    "fixed":          dict(recVar=0.0, retry=False, search="gallop"),   # recruitVar fix (+ new search)
    "fixed+retry":    dict(recVar=0.0, retry=True, search="gallop"),    # full new code
}


def init(fd, idx, recVar, retry, search, outdir):
    sp = "_".join(fd["scientific"][idx].split()[:2])
    A = np.array([fd["Lmean"][idx], fd["Lstd"][idx]])
    G = np.array([fd["Kmean"][idx], fd["Kstd"][idx]])
    b = fd["bmean"][idx] + np.random.randn() * fd["bstd"][idx] / 20
    a = 10 ** (fd["slope"][idx] * b + fd["inter"][idx])
    maxage = int(fd["max age"][idx])
    rmax = -1. * np.log10(maxage / G[0]) - 0.25
    rmin = -1. * np.log10(maxage / G[0]) - 4.75
    rstep = 48
    steps = np.logspace(rmin, rmax, rstep)
    winf = a * A[0] ** b / 1000
    minsize = 0.2 * winf
    bg = np.floor(1e5 * winf ** 1.2)

    calls = [0]
    phase = {0: 0.0, 1: 0.0}  # seconds in recruitment (nfished=0) / fishing (nfished=1) tests

    def run(fr, rp, rv, nf):
        calls[0] += 1
        t = time.time()
        r = compute_pop_msy(outdir=outdir, fishingRates=np.zeros([1]) + fr, nstocks=1, species=sp, asympLen=A, growthCoef=G,
                               lenWtCoef=a, lenWtPower=b, maxage=maxage, minsize=minsize, reprodper=rp, backgroundRes=bg,
                               msave=False, iteration=0, btarget=1, rptest=True, environ=False, recruitVar=rv,
                               conn_matrix=np.array(None), rotation=0, nyr=0, sizes=False, minCatch=0, maxCatch=None,
                               temperature=np.array(None), massChance=None, massMort=None, nfished=nf)
        phase[nf] += time.time() - t
        return r

    ri = 0
    maxfish = 0.0
    passes = 0
    firstFishStep = None
    while maxfish == 0.0 and ri < rstep:
        passes += 1
        rslap = True
        while rslap:
            if ri < rstep:
                rp = steps[ri]
                rslap = run(0.0, rp, recVar, 0)
                minrec = rp
                minrecIdx = ri
                ri += 1
            else:
                minrec = steps[-1]
                minrecIdx = rstep - 1
                rslap = False
        if search == "linear":
            fishStep = 0
            while not run(fishStep / 100, minrec, 0.5, 1):
                fishStep += 1
            result = max(fishStep - 1, 0)
        else:  # gallop from 8%, then bisect (mirrors simulator.py)
            hi_s, lo_c, pct = 0, None, 8
            while lo_c is None and hi_s < 100:
                if not run(pct / 100, minrec, 0.5, 1):
                    hi_s = pct
                    pct = min(pct * 2, 100)
                else:
                    lo_c = pct
            if lo_c is not None:
                while lo_c - hi_s > 1:
                    pct = (hi_s + lo_c) // 2
                    if not run(pct / 100, minrec, 0.5, 1):
                        hi_s = pct
                    else:
                        lo_c = pct
            result = hi_s
        if firstFishStep is None:
            firstFishStep = result
        maxfish = result / 100
        if not retry:
            break
    return dict(minrecIdx=minrecIdx, firstMaxfishPct=firstFishStep, maxfish=maxfish,
                passes=passes, modelRuns=calls[0], recruitSeconds=round(phase[0], 1), fishSeconds=round(phase[1], 1))


class InitTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise InitTimeout()


def job(idx, cfg, rep, outdir):
    import signal
    seed = int.from_bytes(os.urandom(4), "little")
    np.random.seed(seed)
    fd = pd.read_excel(os.path.join(REPO, "fish_growth_data2.xlsx"))
    timeout = int(os.environ.get("INIT_TIMEOUT", "0"))
    t0 = time.time()
    if timeout:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(timeout)
    try:
        r = init(fd, idx, outdir=outdir, **CONFIGS[cfg])
        r["timedOut"] = False
    except InitTimeout:
        r = dict(minrecIdx=None, firstMaxfishPct=None, maxfish=None, passes=None, modelRuns=None,
                 recruitSeconds=None, fishSeconds=None, timedOut=True)
    finally:
        if timeout:
            signal.alarm(0)
    r.update(species=fd["scientific"][idx], idx=idx, config=cfg, rep=rep, seconds=round(time.time() - t0, 1), seed=seed)
    return r


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    species = [int(s) for s in sys.argv[2].split(",")]
    reps = int(sys.argv[3])
    out = sys.argv[4]
    configs = sys.argv[5].split(",") if len(sys.argv) > 5 else list(CONFIGS)
    workers = int(os.environ.get("WORKERS", "20"))
    outdir = os.path.join(os.path.dirname(out), "simout") + "/"
    fields = ["species", "idx", "config", "rep", "maxfish", "firstMaxfishPct", "minrecIdx", "passes",
              "modelRuns", "recruitSeconds", "fishSeconds", "seconds", "seed", "timedOut"]
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f, ProcessPoolExecutor(workers) as ex:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        # interleave configs so partial results stay balanced
        futs = [ex.submit(job, i, c, r, outdir) for r in range(reps) for i in species for c in configs]
        done = 0
        for fu in as_completed(futs):
            w.writerow(fu.result())
            f.flush()
            done += 1
            print(f"{done}/{len(futs)}", flush=True)
