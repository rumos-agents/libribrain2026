"""Per-word mixing of base vs phoneme models: score_c = a_c * B_c + (1 - a_c) * P_c (B, P = base3 / ph3 ensembles,
prior-corrected log-softmax). Cross-validated over chunks of the pooled val+test rows (tune on one half, score the
other; SPLITS halvings x 2). Variants:
  free       : a_c in GRID per word, coordinate ascent of macro top-10 on the tuning half
  constrained: a_c = 0.5 unless the tuning half shows a clear per-word recall difference (|diff| >= THR and
               n >= MIN_N), then 0.75 towards the better model type
Reference: a_c = 0.5 for all words (= the submitted 6-model ensemble up to normalisation).
Usage: python analysis/per_word_mix.py [splits=5]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
THR, MIN_N = 0.10, 30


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
    mix = lambda a, idx: a[None] * B[idx] + (1 - a[None]) * P[idx]
    rng = np.random.default_rng(0)
    res = {"ref 0.5": [], "free": [], "constrained": []}
    for _ in range(splits):
        h = rng.random(len(lens)) < 0.5
        A = h[grp]
        for tr, te in ((A, ~A), (~A, A)):
            ti, ei = np.nonzero(tr)[0], np.nonzero(te)[0]
            half = np.full(50, 0.5)
            res["ref 0.5"].append(macro(mix(half, ei), y[ei]))
            a = half.copy()                                   # free: coordinate ascent
            for _ in range(2):
                for c in range(50):
                    best, bv = -1, 0.5
                    for v in GRID:
                        a[c] = v
                        m = macro(mix(a, ti), y[ti])
                        if m > best + 1e-9:
                            best, bv = m, v
                    a[c] = bv
            res["free"].append(macro(mix(a, ei), y[ei]))
            hb, hp = hits(B[ti], y[ti]), hits(P[ti], y[ti])   # constrained: only clear per-word differences
            a2 = half.copy()
            for c in range(50):
                mc = y[ti] == c
                if mc.sum() >= MIN_N:
                    d = hp[mc].mean() - hb[mc].mean()
                    if abs(d) >= THR:
                        a2[c] = 0.25 if d > 0 else 0.75
            res["constrained"].append(macro(mix(a2, ei), y[ei]))
    ref = np.array(res["ref 0.5"])
    for k in ("free", "constrained"):
        d = np.array(res[k]) - ref
        print(f"{k:12s}: held-out {np.mean(res[k]):.4f} vs ref {ref.mean():.4f}: gain {d.mean():+.4f} (sd {d.std():.4f}, se ~{d.std() / np.sqrt(len(d) / 2):.4f})")


if __name__ == "__main__":
    main()
