"""Rank candidate ensembles on the pooled val+test sentence rows (per-model export from export_preds.py PER_MODEL=1).
Score = mean over members of log-softmax(full head)[:, :50] - tau * log prior (renormalised); metric: macro top-10
over competition-word rows; pooled / val / test, and the paired bootstrap difference vs the reference (submitted 6).
Usage: python analysis/rank_ensembles.py analysis/cache/valtest_all13_per50.npz analysis/cache/valtest_all13.npz
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

SHORT = ["base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1",
         "f0_base_s0", "f0_ph1_s0", "f0_base_s1", "f1_base_s0", "f1_ph1_s0", "f1_base_s1", "big14k"]


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def hits(s, y):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return rank <= 10


def macro(h, y):
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def main():
    per = np.load(sys.argv[1])["per"].astype(np.float64)          # [M, n, 50]
    z = np.load(sys.argv[2])
    v50, lens, split = z["v50"], z["lens"], np.repeat(z["split"], z["lens"])
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    sc = v50 >= 0
    y, sp = v50[sc], split[sc]
    P = per[:, sc]
    idx = {n: i for i, n in enumerate(SHORT)}

    def score(members, tau=1.0):
        return lsm(np.mean([lsm(P[idx[m]] - tau * lp) for m in members], 0))

    old6 = SHORT[:6]
    fold6 = SHORT[6:12]
    cands = {
        "old6 (submitted)": (old6, 1.0), "old6 tau 0.75": (old6, 0.75), "old6 tau 1.25": (old6, 1.25),
        "fold6": (fold6, 1.0), "all12": (old6 + fold6, 1.0), "all12 + big": (SHORT, 1.0),
        "old base3": (old6[:3], 1.0), "old ph3": (old6[3:], 1.0), "fold base4": (["f0_base_s0", "f0_base_s1", "f1_base_s0", "f1_base_s1"], 1.0),
        "fold ph2": (["f0_ph1_s0", "f1_ph1_s0"], 1.0), "old6 + big": (old6 + ["big14k"], 1.0),
        "best3 by val (see below)": None,
    }
    # greedy forward selection on the VAL split only, reported on TEST (honest estimate for a selected subset)
    chosen, pool = [], list(SHORT)
    v = sp == 1
    for _ in range(6):
        best = max(pool, key=lambda m: macro(hits(score(chosen + [m])[v], y[v]), y[v]))
        chosen.append(best)
        pool.remove(best)
    cands["greedy6 on val"] = (chosen, 1.0)
    cands.pop("best3 by val (see below)")
    ref = score(old6)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(300)]
    href = hits(ref, y)
    print(f"scored rows {len(y)} (val {int(v.sum())}, test {int((sp == 2).sum())}); greedy order on val: {chosen}")
    print(f"{'candidate':26s} {'pooled':>7s} {'val':>6s} {'test':>6s} {'vs old6':>8s} {'sd':>6s}")
    for name, (mem, tau) in cands.items():
        s = score(mem, tau)
        h = hits(s, y)
        d = [macro(h[i], y[i]) - macro(href[i], y[i]) for i in boots]
        print(f"{name:26s} {macro(h, y):7.3f} {macro(h[v], y[v]):6.3f} {macro(h[~v], y[~v]):6.3f} "
              f"{macro(h, y) - macro(href, y):+8.3f} {np.std(d):6.3f}", flush=True)


if __name__ == "__main__":
    main()
