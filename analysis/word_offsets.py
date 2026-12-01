"""Per-word additive score offsets fitted to maximise the competition metric (macro recall@10 over the 50 words),
cross-validated over chunks of the pooled val+test sentence rows (submitted 6-model ensemble, tau 1).

Fit: coordinate ascent over the 50 offsets on the tuning half (grid GRID per word, SWEEPS sweeps, optional shrink),
then score the held-out half; repeated over SPLITS random halvings x 2 directions. Reports the held-out gain over no
offsets, and the offsets fitted on ALL rows (what would be applied to the holdout).
Usage: python analysis/word_offsets.py [splits=5]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

GRID = np.round(np.arange(-1.2, 1.21, 0.1), 2)
SWEEPS = 3


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def macro(s, y):
    k10 = np.partition(-s, 9, axis=1)[:, 9]                       # 10th largest score (negated)
    hit = -s[np.arange(len(y)), y] <= k10
    return float(np.mean([hit[y == c].mean() for c in np.unique(y)]))


def fit(s, y):
    b = np.zeros(50)
    for _ in range(SWEEPS):
        for c in np.random.default_rng(0).permutation(50):
            best, bv = -1, 0.0
            for v in GRID:
                b[c] = v
                a = macro(s + b, y)
                if a > best + 1e-9:
                    best, bv = a, v
            b[c] = bv
    return b


def main():
    splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"][:6].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens = z["v50"], z["lens"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    S = lsm(np.mean([lsm(p - lp) for p in per], 0))
    sc = v50 >= 0
    s, y = S[sc], v50[sc]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    rng = np.random.default_rng(0)
    gains = []
    for k in range(splits):
        h = rng.random(len(lens)) < 0.5
        A = h[grp]
        for tr, te in ((A, ~A), (~A, A)):
            b = fit(s[tr], y[tr])
            g = macro(s[te] + b, y[te]) - macro(s[te], y[te])
            gains.append(g)
            print(f"  split {k}: tuned on {tr.sum()} rows -> held-out gain {g:+.4f} (base {macro(s[te], y[te]):.3f})", flush=True)
    gains = np.array(gains)
    print(f"held-out gain from per-word offsets: {gains.mean():+.4f} (sd {gains.std():.4f}, se ~{gains.std() / np.sqrt(len(gains) / 2):.4f})")
    b = fit(s, y)
    np.save(os.path.join(ROOT, "analysis/cache/word_offsets_ens6.npy"), b)
    o = np.argsort(b)
    print("offsets fitted on all rows (most negative / most positive): " + ", ".join(f"{VOCAB50_NORM[c]} {b[c]:+.1f}" for c in o[:8])
          + " ... " + ", ".join(f"{VOCAB50_NORM[c]} {b[c]:+.1f}" for c in o[-8:]))
    print(f"in-sample: base {macro(s, y):.3f} -> with offsets {macro(s + b, y):.3f}")


if __name__ == "__main__":
    main()
