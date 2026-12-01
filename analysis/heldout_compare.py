"""Variants vs controls on the frac75 HELD-OUT recordings (models that did not train on them): macro top-10 per
model, pair means, difference with a recording-level bootstrap SD (resample whole sessions).
Usage: python analysis/heldout_compare.py <dir> <ctrl idx,idx> <group name:idx,idx> [...]"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def hits(L, y):
    k = np.partition(-L, 9, 1)[:, 9]
    return -L[np.arange(len(y)), y] <= k


def macro_h(h, y):
    return np.mean([h[y == c].mean() for c in np.unique(y)])


def main():
    d, ctrl = sys.argv[1], [int(i) for i in sys.argv[2].split(",")]
    groups = [(g.split(":")[0], [int(i) for i in g.split(":")[1].split(",")]) for g in sys.argv[3:]]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    fs = sorted(glob.glob(os.path.join(ROOT, f"analysis/cache/{d}/sess/*.npz")))
    idx = sorted(set(ctrl) | {i for _, g in groups for i in g})
    H, Y, S, T = {i: [] for i in idx}, [], [], []
    for si, fn in enumerate(fs):
        z = np.load(fn)
        m = z["v50"] >= 0
        y = z["v50"][m].astype(np.int64)
        for i in idx:
            H[i].append(hits(lsm(z["per"][i].astype(np.float64) - lp)[m], y))
        Y.append(y)
        S.append(np.full(len(y), si))
        T.append(np.full(len(y), "Moth" in os.path.basename(fn)))
    y, s, moth = np.concatenate(Y), np.concatenate(S), np.concatenate(T)
    H = {i: np.concatenate(v) for i, v in H.items()}
    rng = np.random.default_rng(0)
    rows_of = [np.nonzero(s == k)[0] for k in range(len(fs))]
    boots = [np.concatenate([rows_of[k] for k in rng.choice(len(fs), len(fs))]) for _ in range(200)]
    print(f"{len(fs)} held-out recordings, {len(y)} scored rows ({int(moth.sum())} TheMoth)")
    for tag, sub in (("all", np.ones(len(y), bool)), ("Sherlock", ~moth), ("TheMoth", moth)):
        c = np.mean([macro_h(H[i][sub], y[sub]) for i in ctrl])
        print(f"[{tag}] controls {[round(macro_h(H[i][sub], y[sub]), 4) for i in ctrl]} mean {c:.4f}")
        for name, g in groups:
            v = [macro_h(H[i][sub], y[sub]) for i in g]
            bd = []
            for bi in boots:
                bi = bi[sub[bi]]
                bd.append(np.mean([macro_h(H[i][bi], y[bi]) for i in g]) - np.mean([macro_h(H[i][bi], y[bi]) for i in ctrl]))
            print(f"   {name:10s} {np.round(v, 4)} diff {np.mean(v) - c:+.4f} (recording-bootstrap sd {np.std(bd):.4f})")


if __name__ == "__main__":
    main()
