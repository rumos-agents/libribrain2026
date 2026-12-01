"""Why are words followed by a long gap decoded badly? Pooled val+test rows, submitted ensemble (J, tau 1).
Per gap bin: macro top-10 of J, of the gap-only term D (per-word KDE of the gap, train words), most frequent true words,
most frequent top-1 predictions; and a CV test of a gap-bin-specific D weight (J + w_bin * D).
D is 0 for chunk-final words (as on the holdout). Usage: python analysis/gap_analysis.py
"""
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

BINS = [(0, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 10)]
GRID = (0, 0.25, 0.5, 1.0, 1.5, 2.0)


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def hits(s, y):
    k10 = np.partition(-s, 9, axis=1)[:, 9]
    return -s[np.arange(len(y)), y] <= k10


def macro(h, y):
    return float(np.mean([h[y == c].mean() for c in np.unique(y)])) if len(y) else float("nan")


def main():
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"][:6].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, gi = z["v50"], z["lens"], z["gidx"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    J = lsm(np.mean([lsm(p - lp) for p in per], 0))
    ix = np.load(os.path.join(ROOT, "data/index/index.npz"))
    on, sess, zv, split = ix["onset"].astype(float), ix["sess"], ix["v50"], ix["split"]
    nxt = np.full(len(on), np.nan)
    same = sess[1:] == sess[:-1]
    nxt[:-1][same] = on[1:][same] - on[:-1][same]
    last = np.zeros(len(J), bool)
    last[np.cumsum(lens) - 1] = True
    gap = nxt[gi]
    have = ~last & ~np.isnan(gap)
    rng = np.random.default_rng(1)
    D = np.zeros_like(J)
    for c in range(50):
        tr = np.nonzero((zv == c) & (split == 0) & ~np.isnan(nxt) & (nxt < 3))[0]
        tr = rng.choice(tr, min(3000, len(tr)), replace=False)
        d2 = ((gap[have][:, None] - nxt[tr][None]) / 0.02) ** 2
        D[have, c] = np.log(np.exp(-0.5 * d2).mean(1) + 1e-12)
    D[have] = lsm(D[have]) - lp                                   # likelihood ratio vs the training prior
    sc = (v50 >= 0) & have
    y, Js, Ds, g = v50[sc], J[sc], D[sc], gap[sc]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    for lo, hi in BINS:
        m = (g >= lo) & (g < hi)
        yt = Counter(VOCAB50_NORM[c] for c in y[m]).most_common(6)
        pt = Counter(VOCAB50_NORM[c] for c in Js[m].argmax(1)).most_common(6)
        print(f"gap {lo}-{hi}s: n {m.sum():5d} | J {macro(hits(Js[m], y[m]), y[m]):.3f}  D alone {macro(hits(Ds[m], y[m]), y[m]):.3f} | "
              f"true: {', '.join(f'{w} {n}' for w, n in yt)} | J top-1: {', '.join(f'{w} {n}' for w, n in pt)}")
    rs = np.random.default_rng(0)
    res = {"global": [], "per-bin": [], "none": []}
    binid = np.digitize(g, [b[0] for b in BINS[1:]])
    for _ in range(10):
        h = rs.random(len(lens)) < 0.5
        A = h[grp]
        for tr, te in ((A, ~A), (~A, A)):
            res["none"].append(macro(hits(Js[te], y[te]), y[te]))
            wg = max(GRID, key=lambda w: macro(hits(Js[tr] + w * Ds[tr], y[tr]), y[tr]))
            res["global"].append(macro(hits(Js[te] + wg * Ds[te], y[te]), y[te]))
            wb = np.zeros(len(BINS))
            for k in range(len(BINS)):                            # fit each bin's weight on its own rows
                mk = tr & (binid == k)
                wb[k] = max(GRID, key=lambda w: macro(hits(Js[mk] + w * Ds[mk], y[mk]), y[mk]))
            res["per-bin"].append(macro(hits(Js[te] + wb[binid[te]][:, None] * Ds[te], y[te]), y[te]))
    base = np.array(res["none"])
    for k in ("global", "per-bin"):
        d = np.array(res[k]) - base
        print(f"CV J + {k} D weight: {np.mean(res[k]):.3f} vs J {base.mean():.3f}: gain {d.mean():+.4f} (sd {d.std():.4f})")
    print(f"(rows with a known gap: {sc.sum()} of {(v50 >= 0).sum()} scored; chunk-final words excluded)")


if __name__ == "__main__":
    main()
