"""Per-word statistics with significance on ALL held-out data (pooled val+test sentence rows, 7774 scored words).
For each of the 50 words: n, recall@10 of the submitted ensemble (with bootstrap CI), base3 vs ph3 recall, their
difference with a paired cluster bootstrap over chunks (z), and Benjamini-Hochberg q-values over the 50 words.
Usage: python analysis/per_word_sig.py
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def main():
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens = z["v50"], z["lens"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    ens = lambda ids: lsm(np.mean([lsm(per[i] - lp) for i in ids], 0))
    sc = v50 >= 0
    y = v50[sc]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]

    def hits(S):
        s = S[sc]
        k = np.partition(-s, 9, 1)[:, 9]
        return -s[np.arange(len(y)), y] <= k

    hE, hB, hP = hits(ens(range(6))), hits(ens([0, 1, 2])), hits(ens([3, 4, 5]))
    chunks = np.unique(grp)
    rows_of = {c: np.nonzero(grp == c)[0] for c in chunks}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([rows_of[c] for c in rng.choice(chunks, len(chunks))]) for _ in range(500)]
    out = []
    for c in range(50):
        m = y == c
        n = int(m.sum())
        rec = hE[m].mean()
        bE, bD = [], []
        for bi in boots:
            sel = bi[y[bi] == c]
            if len(sel):
                bE.append(hE[sel].mean())
                bD.append(hP[sel].mean() - hB[sel].mean())
        d = hP[m].mean() - hB[m].mean()
        sd = np.std(bD)
        zz = d / sd if sd > 0 else 0.0
        p = math.erfc(abs(zz) / math.sqrt(2))
        out.append((c, n, rec, np.percentile(bE, 2.5), np.percentile(bE, 97.5), hB[m].mean(), hP[m].mean(), d, zz, p))
    ps = np.array([o[-1] for o in out])
    order = np.argsort(ps)
    q = np.empty(50)
    q[order] = np.minimum.accumulate((ps[order] * 50 / np.arange(1, 51))[::-1])[::-1]
    print(f"{'word':8s} {'n':>5s} {'ens rec':>7s} {'95% CI':>13s} {'base':>6s} {'phon':>6s} {'ph-base':>8s} {'z':>6s} {'q (BH)':>7s}")
    for i in np.argsort([o[2] for o in out]):
        c, n, rec, lo, hi, b, p_, d, zz, _ = out[i]
        flag = " *" if q[i] < 0.1 else ""
        print(f"{VOCAB50_NORM[c]:8s} {n:5d} {rec:7.2f} [{lo:4.2f}, {hi:4.2f}] {b:6.2f} {p_:6.2f} {d:+8.2f} {zz:+6.1f} {q[i]:7.3f}{flag}")
    print(f"words with phoneme-vs-base difference at FDR q < 0.1: {int((q < 0.1).sum())} of 50; |z| > 2: {int(sum(abs(o[8]) > 2 for o in out))}")


if __name__ == "__main__":
    main()
