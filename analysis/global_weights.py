"""Can ONE weight per model (17 parameters, not 850) make 'ensemble everything' at least as good as the submitted 6?

Pool: 17 single models (prior-corrected 50-way log-softmax). Weights fitted on one split, scored (macro top-10) on the
other (val->test and test->val), vs the submitted 6-model equal-weight ensemble:
  eq17      : equal weights over all 17
  nll       : convex weights (+ free scale) maximising the mean log-prob of the true word on the tuning split
  caruana   : greedy forward selection with replacement (Caruana 2004), criterion macro top-10 on the tuning split
Usage: python analysis/global_weights.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from word_disc import N13, N4  # noqa: E402


def fit_nll(L, y, steps=400, lr=0.5):
    M = len(L)
    th, ls = np.zeros(M), 0.0
    ar = np.arange(len(y))
    for _ in range(steps):
        w = np.exp(th - th.max()); w /= w.sum()
        s = np.exp(ls)
        Z = np.einsum("m,mnc->nc", w, L)
        P = np.exp(lsm(s * Z))
        G = -P; G[ar, y] += 1                                          # d logp / d(sZ)
        gw = s * np.einsum("nc,mnc->m", G, L) / len(y)
        gs = s * (G * Z).sum() / len(y)
        th += lr * w * (gw - (w * gw).sum())                           # softmax chain rule
        ls += lr * gs
    w = np.exp(th - th.max())
    return w / w.sum()


def fit_caruana(L, y, steps=40):
    cnt = np.zeros(len(L))
    acc = None
    for _ in range(steps):
        best, bm = -1, 0
        for m in range(len(L)):
            S = L[m] if acc is None else (acc + L[m])
            v = macro(S, y)
            if v > best:
                best, bm = v, m
        cnt[bm] += 1
        acc = L[bm].copy() if acc is None else acc + L[bm]
    return cnt / cnt.sum()


def main():
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split = z["v50"], z["lens"], z["split"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    sc = v50 >= 0
    y = v50[sc]
    L = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    names = N13 + N4
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    isval = (split == 1)[grp]
    ens = lambda w, idx: np.einsum("m,mnc->nc", w, L[:, idx])
    w6 = np.r_[np.ones(6), np.zeros(11)] / 6
    print("single models (val / test): " + ", ".join(
        f"{n} {macro(L[i][isval], y[isval]):.3f}/{macro(L[i][~isval], y[~isval]):.3f}" for i, n in enumerate(names)))
    for tag, A, B in (("val->test", isval, ~isval), ("test->val", ~isval, isval)):
        ref = macro(ens(w6, B), y[B])
        res = {"eq17": np.ones(17) / 17, "nll": fit_nll(L[:, A], y[A]), "caruana": fit_caruana(L[:, A], y[A])}
        print(f"{tag}: submitted 6 = {ref:.4f}")
        for k, w in res.items():
            top = ", ".join(f"{names[i]} {w[i]:.2f}" for i in np.argsort(-w)[:6] if w[i] > 0.01)
            print(f"  {k:8s} {macro(ens(w, B), y[B]):.4f} ({macro(ens(w, B), y[B]) - ref:+.4f})  weights: {top}")


if __name__ == "__main__":
    main()
