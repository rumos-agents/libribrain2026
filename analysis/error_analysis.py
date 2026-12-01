"""Where does the joint ensemble miss? Pooled val+test sentence rows (analysis/cache/valtest_all13*.npz, first 6
models = the submitted ensemble), competition-word rows only. Hit = true word in the top-10 (tau 1).
Breakdowns: per word (recall@10, train count), position in chunk, gap to next onset, corpus, rank of misses,
top-1 confusions. Usage: python analysis/error_analysis.py
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def main():
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"][:6].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, gi = z["v50"], z["lens"], z["gidx"]
    task = np.repeat(z["task"], lens)
    pos = np.concatenate([np.arange(n) for n in lens])
    nlen = np.repeat(lens, lens)
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    S = lsm(np.mean([lsm(p - lp) for p in per], 0))
    ix = np.load(os.path.join(ROOT, "data/index/index.npz"))
    on, sess = ix["onset"].astype(float), ix["sess"]
    nxt = np.full(len(on), np.nan)
    same = sess[1:] == sess[:-1]
    nxt[:-1][same] = on[1:][same] - on[:-1][same]
    sc = v50 >= 0
    y = v50[sc]
    s = S[sc]
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    hit = rank <= 10
    macro = lambda m: float(np.mean([hit[m][y[m] == c].mean() for c in np.unique(y[m])])) if m.any() else float("nan")
    print(f"scored rows {len(y)}; macro top-10 {macro(np.ones(len(y), bool)):.3f}; micro {hit.mean():.3f}")
    # per word
    rec = np.array([hit[y == c].mean() for c in range(50)])
    n_c = np.array([(y == c).sum() for c in range(50)])
    order = np.argsort(rec)
    print("\nper word recall@10 (worst 12):  " + ", ".join(f"{VOCAB50_NORM[c]} {rec[c]:.2f} (n {n_c[c]}, train {int(f[c])})" for c in order[:12]))
    print("per word recall@10 (best 12):   " + ", ".join(f"{VOCAB50_NORM[c]} {rec[c]:.2f} (n {n_c[c]})" for c in order[-12:][::-1]))
    print(f"corr(recall, log train count) {np.corrcoef(rec, np.log(f))[0, 1]:+.2f}; corr(recall, n eval) {np.corrcoef(rec, n_c)[0, 1]:+.2f}")
    # position in chunk
    p, L = pos[sc], nlen[sc]
    print("\nby position in chunk: " + " | ".join(f"{nm} {macro(m):.3f} (n {m.sum()})" for nm, m in
          (("first", p == 0), ("second", p == 1), ("middle", (p >= 2) & (p < L - 1)), ("last", (p == L - 1) & (L > 1)))))
    # gap to next onset
    g = nxt[gi[sc]]
    bins = [0, 0.1, 0.15, 0.2, 0.3, 0.5, 10]
    print("by gap to next onset (s): " + " | ".join(
        f"{lo}-{hi}: {macro((g >= lo) & (g < hi)):.3f} (n {((g >= lo) & (g < hi)).sum()})" for lo, hi in zip(bins[:-1], bins[1:])))
    # corpus
    t = task[sc]
    print("by corpus: " + " | ".join(f"{c} {macro(t == c):.3f} (n {(t == c).sum()})" for c in np.unique(t)))
    # misses: how far off
    mr = rank[~hit]
    print(f"\nmisses {len(mr)} ({(~hit).mean():.2f} of rows): rank 11-15 {np.mean(mr <= 15):.2f}, 16-25 {np.mean((mr > 15) & (mr <= 25)):.2f}, "
          f">25 {np.mean(mr > 25):.2f}; median rank {np.median(mr):.0f}")
    # confusions
    top1 = s.argmax(1)
    wrong = top1 != y
    pairs = Counter((VOCAB50_NORM[a], VOCAB50_NORM[b]) for a, b in zip(y[wrong], top1[wrong]))
    print("top-1 confusions (true -> predicted), most frequent: " + ", ".join(f"{a}->{b} {n}" for (a, b), n in pairs.most_common(15)))
    tops = Counter(VOCAB50_NORM[b] for b in top1)
    print("most frequent top-1 predictions: " + ", ".join(f"{w} {n / len(top1):.2f}" for w, n in tops.most_common(10)))
    # which words appear most in top-10 lists overall (bias)
    t10 = np.argsort(-s, 1)[:, :10]
    c10 = np.bincount(t10.ravel(), minlength=50) / len(s)
    o = np.argsort(-c10)
    print("share of rows whose top-10 contains the word (most / least): " + ", ".join(f"{VOCAB50_NORM[c]} {c10[c]:.2f}" for c in o[:8])
          + " ... " + ", ".join(f"{VOCAB50_NORM[c]} {c10[c]:.2f}" for c in o[-8:]))


if __name__ == "__main__":
    main()
