"""Per-word model quality measured by the LOG-PROBABILITY of the true word (smooth) instead of top-10 hits (binary).

1. Precision: per word, base3 vs ph3 difference in (a) top-10 hit rate and (b) mean log-prob of the true word (50-way,
   prior-corrected, renormalised), with paired cluster-bootstrap SDs -> z-scores; how many words reach |z| > 2.
2. Usefulness (CV over chunks): per-word mixing weight a_c for score = a_c*B + (1-a_c)*P, chosen on the tuning half to
   maximise the mean log-prob of the true word on that word's rows (grid), optionally shrunk to 0.5 by a factor;
   evaluated by macro TOP-10 on the held-out half vs the plain 50/50 mix.
Usage: python analysis/per_word_logp.py [splits=5]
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


def hits(s, y):
    k = np.partition(-s, 9, 1)[:, 9]
    return -s[np.arange(len(y)), y] <= k


def macro(s, y):
    h = hits(s, y)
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
    ar = np.arange(len(y))
    lpB, lpP = B[ar, y], P[ar, y]
    hB, hP = hits(B, y), hits(P, y)
    chunks = np.unique(grp)
    rows_of = {c: np.nonzero(grp == c)[0] for c in chunks}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([rows_of[c] for c in rng.choice(chunks, len(chunks))]) for _ in range(300)]
    zh, zl = [], []
    for c in range(50):
        dh, dl = [], []
        for bi in boots:
            sel = bi[y[bi] == c]
            if len(sel):
                dh.append(hP[sel].mean() - hB[sel].mean())
                dl.append(lpP[sel].mean() - lpB[sel].mean())
        m = y == c
        zh.append((hP[m].mean() - hB[m].mean()) / (np.std(dh) + 1e-12))
        zl.append((lpP[m].mean() - lpB[m].mean()) / (np.std(dl) + 1e-12))
    zh, zl = np.abs(np.array(zh)), np.abs(np.array(zl))
    print(f"per-word base-vs-phoneme |z|: top-10 hits median {np.median(zh):.2f}, |z|>2 for {int((zh > 2).sum())} words; "
          f"log-prob median {np.median(zl):.2f}, |z|>2 for {int((zl > 2).sum())} words")
    res = {k: [] for k in ("ref", "logp a", "logp a shrunk .5")}
    for _ in range(splits):
        h = rng.random(len(lens)) < 0.5
        A = h[grp]
        for tr, te in ((A, ~A), (~A, A)):
            ti, ei = np.nonzero(tr)[0], np.nonzero(te)[0]
            a = np.full(50, 0.5)
            for c in range(50):
                rc = ti[y[ti] == c]
                if len(rc) == 0:
                    continue
                best = max(GRID, key=lambda v: lsm(v * B[rc] + (1 - v) * P[rc])[np.arange(len(rc)), c].mean())
                a[c] = best
            mixf = lambda w, idx: w[None] * B[idx] + (1 - w[None]) * P[idx]
            res["ref"].append(macro(mixf(np.full(50, 0.5), ei), y[ei]))
            res["logp a"].append(macro(mixf(a, ei), y[ei]))
            res["logp a shrunk .5"].append(macro(mixf(0.5 + 0.5 * (a - 0.5), ei), y[ei]))
    ref = np.array(res["ref"])
    for k in ("logp a", "logp a shrunk .5"):
        d = np.array(res[k]) - ref
        print(f"{k:18s}: held-out top-10 {np.mean(res[k]):.4f} vs 50/50 {ref.mean():.4f}: gain {d.mean():+.4f} (sd {d.std():.4f})")


if __name__ == "__main__":
    main()
