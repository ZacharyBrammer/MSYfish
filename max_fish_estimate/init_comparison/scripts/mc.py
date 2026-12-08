"""Monte Carlo replay of fishing-rate search strategies against surveyed per-rate outcomes and costs.

For each species: survival probability p(f) is the monotone (non-increasing) fit of observed survival at each
surveyed rate, linearly interpolated between surveyed rates. Run cost is drawn from the observed run times at the
nearest surveyed rate with the same outcome.
"""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
rng = np.random.default_rng(1)


def pava_decreasing(y, w):
    # pool-adjacent-violators for a non-increasing fit
    y = list(map(float, y)); w = list(map(float, w)); blocks = [[y[i], w[i], 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


class Species:
    def __init__(self, g):
        self.name = g.species.iloc[0]
        s = g.groupby("fishPct").agg(surv=("collapsed", lambda c: 1 - c.mean()), n=("collapsed", "size"))
        self.rates = s.index.values.astype(float)
        self.p = pava_decreasing(s.surv.values, s.n.values)
        self.pool = {(r, o): g[(g.fishPct == r) & (g.collapsed == o)].seconds.values for r in self.rates for o in (True, False)}
        self.raw = s

    def prob(self, f):
        return float(np.interp(f, self.rates, self.p, right=0.0))

    def cost(self, f, collapsed):
        order = self.rates[np.argsort(np.abs(self.rates - f), kind="stable")]
        for r in order:
            v = self.pool[(r, collapsed)]
            if len(v):
                return float(rng.choice(v))
        raise ValueError

    def threshold(self, q=0.5):
        # highest integer rate whose survival probability is >= q
        fs = np.arange(0, 101)
        ok = [f for f in fs if self.prob(f) >= q]
        return max(ok) if ok else 0


class Trial:
    def __init__(self, sp):
        self.sp, self.cost, self.runs, self.memo = sp, 0.0, 0, {}

    def survives(self, f):
        f = int(f)
        if f in self.memo:
            return self.memo[f]
        surv = rng.random() < self.sp.prob(f)
        self.cost += self.sp.cost(f, not surv)
        self.runs += 1
        self.memo[f] = surv
        return surv


# ---- strategies: return estimated max fishing rate (integer %) ----
def linear(t, start=0):
    f = start
    while t.survives(f):
        f += 1
    return max(f - 1, 0)


def linear1(t):
    return linear(t, start=1)


def coarse_fine(k):
    def s(t):
        f = k
        lo = 0  # 0% assumed viable (an unviable 0% gives the same result: retry)
        while t.survives(f):
            lo = f
            f += k
        # step 1% up from the last surviving coarse rate
        g = lo + 1
        while g < f and t.survives(g):
            g += 1
        return g - 1
    s.__name__ = f"coarse{k}_fine1"
    return s


def gallop(t):
    lo, hi, f = 0, None, 1
    while hi is None:
        if t.survives(f):
            lo = f
            f *= 2
            if f > 100:
                return lo
        else:
            hi = f
    while hi - lo > 1:
        m = (lo + hi) // 2
        if t.survives(m):
            lo = m
        else:
            hi = m
    return lo


def gallop_from(start, factor=2):
    def s(t):
        lo, hi, f = 0, None, start
        while hi is None:
            if t.survives(f):
                lo = f
                f = max(f + 1, int(round(f * factor)))
                if f > 100:
                    return lo
            else:
                hi = f
        while hi - lo > 1:
            m = (lo + hi) // 2
            if t.survives(m):
                lo = m
            else:
                hi = m
        return lo
    s.__name__ = f"gallop_start{start}_x{factor}"
    return s


def bisect_range(top):
    def s(t):
        lo, hi = 0, top
        while hi - lo > 1:
            m = (lo + hi) // 2
            if t.survives(m):
                lo = m
            else:
                hi = m
        return lo
    s.__name__ = f"bisect_0_{top}"
    return s


STRATS = [linear, linear1, coarse_fine(2), coarse_fine(3), coarse_fine(4), coarse_fine(5), gallop,
          gallop_from(2), gallop_from(4), gallop_from(6), gallop_from(8), gallop_from(10), gallop_from(2, 1.5),
          gallop_from(4, 1.5), gallop_from(6, 1.5), gallop_from(8, 1.5),
          bisect_range(16), bisect_range(24), bisect_range(32), bisect_range(64), bisect_range(100)]

if __name__ == "__main__":
    species = [Species(g) for _, g in d.groupby("species")]
    rows = []
    for sp in species:
        for strat in STRATS:
            for _ in range(N):
                t = Trial(sp)
                est = strat(t)
                rows.append((sp.name, strat.__name__, est, t.cost, t.runs))
    r = pd.DataFrame(rows, columns=["species", "strategy", "est", "cost", "runs"])
    r.to_csv(sys.argv[3] if len(sys.argv) > 3 else "mc_results.csv", index=False)
    thr = {sp.name: sp.threshold(0.5) for sp in species}
    r["thr50"] = r.species.map(thr)
    base = r[r.strategy == "linear"].groupby("species").agg(base_cost=("cost", "mean"), base_est=("est", "mean"))
    g = r.groupby(["strategy", "species"]).agg(cost=("cost", "mean"), runs=("runs", "mean"), est=("est", "mean"),
                                               sd=("est", "std"), zero=("est", lambda e: (e == 0).mean()),
                                               thr50=("thr50", "first")).join(base)
    g["rel_cost"] = g.cost / g.base_cost
    g["bias_vs_linear"] = g.est - g.base_est
    g["bias_vs_p50"] = g.est - g.thr50
    summary = g.groupby("strategy").agg(rel_cost=("rel_cost", "mean"), runs=("runs", "mean"),
                                        bias_vs_linear=("bias_vs_linear", "mean"), bias_vs_p50=("bias_vs_p50", "mean"),
                                        sd=("sd", "mean"), zero=("zero", "mean")).sort_values("rel_cost")
    pd.set_option("display.width", 200)
    print("per-species survival curve (fitted p) and p50 threshold:")
    for sp in species:
        print(f"  {sp.name:28} p50={thr[sp.name]:2}%  p@0..15: " + " ".join(f"{sp.prob(f):.1f}" for f in range(16)))
    print("\nsummary (mean over species; rel_cost = mean time / linear's):")
    print(summary.round(2).to_string())
    print("\nper species:")
    print(g[["rel_cost", "runs", "est", "sd", "zero", "thr50"]].round(2).unstack(0)["rel_cost"].round(2).to_string())
