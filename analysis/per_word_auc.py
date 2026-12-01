"""Per-word mixing by DISCRIMINATION (AUC) with level-free mixing; CV over chunks of pooled val+test rows.

For word c, a model type's discrimination = AUC of its score column c between rows whose true word is c and all other
rows (level-invariant). Mixing is level-free: S_c = a_c * (B_c - muB_c) + (1 - a_c) * (P_c - muP_c) + (muB_c + muP_c)/2,
mu = column means on the tuning half, so a_c changes only how c's score varies across rows, not its overall level
(which stays that of the plain 50/50 mix). a_c = argmax over GRID of the tuning-half AUC of S_c (optionally shrunk).
Evaluated by macro top-10 on the held-out half vs the plain 50/50 mix. Also reports per-word AUC precision (z).
Usage: python analysis/per_word_auc.py [splits=5]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

GRID = np.round(np.arange(0, 1.01, 0.1), 2)


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def auc(score, pos):
    r = np.argsort(np.argsort(score)) + 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else 0.5


def macro(s, y):
    k = np.partition(-s, 9, 1)[:, 9]
    h = -s[np.arange(len(y)), y] <= k
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def main():
    splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens = z["v50"], z["lens"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    ens = lambda ids: lsm(np.mean([lsm(per[i] - lp) for i in ids], 0))
    sc = v50 >= 0
    y = v50[sc]
    B, P = ens([0, 1, 2])[sc], ens([3, 4, 5])[sc]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    da = np.array([auc(P[:, c], y == c) - auc(B[:, c], y == c) for c in range(50)])
    print("per-word AUC (all rows) phoneme - base: largest gains " + ", ".join(f"{VOCAB50_NORM[c]} {da[c]:+.3f}" for c in np.argsort(-da)[:6])
          + " | largest losses " + ", ".join(f"{VOCAB50_NORM[c]} {da[c]:+.3f}" for c in np.argsort(da)[:6]))
    rng = np.random.default_rng(0)
    res = {k: [] for k in ("ref 50/50", "level-free 50/50", "AUC weights", "AUC weights shrunk .5")}
    for _ in range(splits):
        h = rng.random(len(lens)) < 0.5
        A = h[grp]
        for tr, te in ((A, ~A), (~A, A)):
            ti, ei = np.nonzero(tr)[0], np.nonzero(te)[0]
            muB, muP = B[ti].mean(0), P[ti].mean(0)
            lvl = (muB + muP) / 2
            mixf = lambda a, idx: a[None] * (B[idx] - muB) + (1 - a[None]) * (P[idx] - muP) + lvl
            a = np.full(50, 0.5)
            for c in range(50):
                pos = y[ti] == c
                if pos.sum() < 2:
                    continue
                a[c] = max(GRID, key=lambda v: auc(v * (B[ti, c] - muB[c]) + (1 - v) * (P[ti, c] - muP[c]), pos))
            res["ref 50/50"].append(macro(0.5 * B[ei] + 0.5 * P[ei], y[ei]))
            res["level-free 50/50"].append(macro(mixf(np.full(50, 0.5), ei), y[ei]))
            res["AUC weights"].append(macro(mixf(a, ei), y[ei]))
            res["AUC weights shrunk .5"].append(macro(mixf(0.5 + 0.5 * (a - 0.5), ei), y[ei]))
    ref = np.array(res["ref 50/50"])
    for k in ("level-free 50/50", "AUC weights", "AUC weights shrunk .5"):
        d = np.array(res[k]) - ref
        print(f"{k:22s}: held-out top-10 {np.mean(res[k]):.4f} vs 50/50 {ref.mean():.4f}: gain {d.mean():+.4f} (sd {d.std():.4f})")


if __name__ == "__main__":
    main()
