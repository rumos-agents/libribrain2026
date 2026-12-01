"""Ensemble combinations on Sherlock1 ses-11 (cached by dascoli_compare.py SAVE_MATS=...).

Ours: mean of log-softmax (over the 47 candidates) of the chosen models' prior-corrected (tau = 1) sentence-mode
scores. + d'Ascoli: + w * row-z-scored cosine scores. Metric: macro top-10 among the 47 candidates.
Out-of-sample estimate: 2-fold over tokens (w chosen on fold A, scored on B and vice versa; mean of the two), repeated
over 20 random splits. Also the paired gain vs our ensemble alone with a token-level bootstrap SD.
Usage: python analysis/combos.py analysis/cache/ses11_mats.npz [extra dascoli npz name in the cache]
"""
import itertools
import sys

import numpy as np

GRID = (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def acc10(s, y, cls):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in cls if (y == c).any()]))


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    names, mats, y50, cand = list(z["names"]), z["mats"], z["y"], list(z["cand"])
    pos = {c: i for i, c in enumerate(cand)}
    y = np.array([pos[v] for v in y50])
    cls = np.unique(y)
    M = {n: m[:, cand] for n, m in zip(names, mats)}
    D = M["dascoli (3 s, MEG only)"]
    D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
    ours = {n.replace(" [sentence]", ""): lsm(M[n]) for n in names if n.endswith("[sentence]")}
    combos = [(k,) for k in ours] + [
        ("base_s0", "base_s1", "base_s2"), ("ph1", "ph1_10p_s0", "ph1_10p_s1"), ("ph05", "ph1"),
        ("base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1"),
        ("base_s0", "base_s1", "base_s2", "ph05", "ph1", "ph1_10p_s0", "ph1_10p_s1"),
        ("base_s0", "base_s1", "base_s2", "ph05", "ph1", "ph1_10p_s0", "ph1_10p_s1", "nobroad"),
        ("timing", "base_s0", "base_s1", "base_s2"),
    ]
    rng = np.random.default_rng(0)
    splits = [rng.random(len(y)) < 0.5 for _ in range(20)]
    print(f"n tokens {len(y)}, classes {len(cls)}; d'Ascoli alone {acc10(D, y, cls):.3f}")
    print(f"{'combo':62s} {'alone':>6s} {'+dasc cv':>8s} {'gain':>6s} {'sd':>5s} {'w(full)':>7s}")
    rows = []
    for c in combos:
        E = np.mean([ours[k] for k in c], 0)
        alone = acc10(E, y, cls)
        cv, ws = [], []
        for h in splits:
            for A, B in ((h, ~h), (~h, h)):
                w = max(GRID, key=lambda w: acc10(E[A] + w * D[A], y[A], cls))
                cv.append(acc10(E[B] + w * D[B], y[B], cls) - acc10(E[B], y[B], cls))
                ws.append(w)
        wf = max(GRID, key=lambda w: acc10(E + w * D, y, cls))
        boot = []
        for _ in range(200):                                  # SD of the paired gain at the full-data w
            i = rng.integers(0, len(y), len(y))
            boot.append(acc10(E[i] + wf * D[i], y[i], cls) - acc10(E[i], y[i], cls))
        g = float(np.mean(cv))
        rows.append((c, alone, alone + g, g, float(np.std(boot)), wf))
        print(f"{'+'.join(c):62s} {alone:6.3f} {alone + g:8.3f} {g:+6.3f} {np.std(boot):5.3f} {wf:7.2f}", flush=True)


if __name__ == "__main__":
    main()
