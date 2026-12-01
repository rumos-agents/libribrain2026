"""Noise-optimal per-word ensemble weights: Fisher discriminant + empirical-Bayes shrinkage (no tuned constants).

Per word c, model scores s_m = L_m[:, c] (prior-corrected 50-way log-softmax). On the FITTING split:
  delta[m, c] = (mean s_m | y = c) - (mean s_m | y != c), divided by the word's pooled within-class SD
  Decompose delta into model-mean + deviation dev[m, c] = T + U + eps:
    eps: sampling noise, SE2[m, c] from chunk bootstraps
    T  : the part that transfers across sessions: tau2 = cov(dev_half1, dev_half2) with halves = disjoint SESSIONS
    U  : session-bound part: sigU2_half = var(dev_half) - tau2 - mean SE2_half; for the full split sigU2_half / 2
  EB posterior mean of T: dev * tau2 / (tau2 + sigU2 + SE2[m, c])  -> delta_hat = model-mean + shrunk dev
  Sigma_c: within-class covariance of (s_1..s_M) (classes centred, averaged), Ledoit-Wolf shrinkage to scaled identity
  weights: w_c = Sigma_c^-1 delta_hat_c (LDA) or delta_hat / diag(Sigma) (diagonal), normalised to sum 1;
  level-free columns (as before). Compared on the OTHER split with: equal pool, LDA without shrinkage (raw delta).
Usage: python analysis/eb_lda.py [pool=all|6]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

REPS = 50


def deltas(L, y):
    """standardised separation [M, 50] and within-class covariances [50, M, M]"""
    M = L.shape[0]
    D, C = np.zeros((M, 50)), np.zeros((50, M, M))
    for c in range(50):
        p = y == c
        if p.sum() < 2:
            D[:, c] = np.nan
            continue
        X1, X0 = L[:, p, c], L[:, ~p, c]
        C[c] = 0.5 * (np.cov(X1) + np.cov(X0))
        sd = np.sqrt(np.diag(C[c]))                      # PER MODEL: d' = separation / own within-class SD
        D[:, c] = (X1.mean(1) - X0.mean(1)) / sd
    return D, C


def lw(L, y, c):
    """Ledoit-Wolf shrunk within-class covariance for word c"""
    p = y == c
    X = np.concatenate([L[:, p, c] - L[:, p, c].mean(1, keepdims=True), L[:, ~p, c] - L[:, ~p, c].mean(1, keepdims=True)], 1).T
    n, M = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / M
    d2 = np.sum((S - mu * np.eye(M)) ** 2) / M
    b2 = min(np.mean([np.sum((np.outer(x, x) - S) ** 2) for x in X[:: max(1, n // 2000)]]) / n / M, d2)
    sh = b2 / d2
    return sh * mu * np.eye(M) + (1 - sh) * S


def dev(D):
    return D - np.nanmean(D, 0)


def main():
    pool = sys.argv[1] if len(sys.argv) > 1 else "all"
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split, gidx = z["v50"], z["lens"], z["split"], z["gidx"]
    sess = np.load(os.path.join(ROOT, "data/index/index.npz"))["sess"][gidx]
    sc = v50 >= 0
    y = v50[sc].astype(np.int64)
    sess = sess[sc]
    L = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    E6 = L[:6].mean(0)
    if pool == "6":
        L = L[:6]
    M = L.shape[0]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    sp = split[grp]
    rng = np.random.default_rng(0)
    for tag, s in (("val->test", 1), ("test->val", 2)):
        A, B = sp == s, sp != s
        LA, yA, gA, sA = L[:, A], y[A], grp[A], sess[A]
        D, _ = deltas(LA, yA)
        ok = np.isfinite(D).all(0) & (np.bincount(yA, minlength=50) >= 10)
        ch = np.unique(gA)
        ro = {c: np.nonzero(gA == c)[0] for c in ch}
        bs = []
        for _ in range(REPS):
            bi = np.concatenate([ro[c] for c in rng.choice(ch, len(ch))])
            bs.append(dev(deltas(LA[:, bi], yA[bi])[0]))
        SE2 = np.nanvar(bs, 0)
        # session halves -> transferable variance tau2 (average over several random session splits)
        us = np.unique(sA)
        tau, sig = [], []
        for _ in range(10):
            hs = np.isin(sA, rng.choice(us, len(us) // 2, replace=False))
            d1, d2 = dev(deltas(LA[:, hs], yA[hs])[0]), dev(deltas(LA[:, ~hs], yA[~hs])[0])
            m = ok & np.isfinite(d1).all(0) & np.isfinite(d2).all(0)
            t = np.mean(d1[:, m] * d2[:, m])
            tau.append(t)
            sig.append(0.5 * (np.var(d1[:, m]) + np.var(d2[:, m])) - t - 2 * np.mean(SE2[:, m]))  # half: SE2 ~ 2x
        tau2, sigU2 = max(np.mean(tau), 0.0), max(np.mean(sig), 0.0) / 2
        dv = dev(D)
        kappa = tau2 / (tau2 + sigU2 + SE2)
        Dhat = np.nanmean(D, 0) + kappa * dv
        print(f"{tag}: tau2 (transferable) {tau2:.5f}, sigU2 (session-bound) {sigU2:.5f}, mean SE2 {np.mean(SE2[:, ok]):.5f};"
              f" shrinkage kappa median {np.median(kappa[:, ok]):.3f}, max {np.max(kappa[:, ok]):.3f}")
        ref = macro(E6[B], y[B])
        muA = LA.mean(1)
        lvl = LA.mean(0).mean(0)

        EA = LA.mean(0)

        def score(W):
            # level- AND spread-preserving: each combined column keeps the equal-weight column's mean and SD (on A)
            CA = np.einsum("mc,mnc->nc", W, LA - muA[:, None, :])
            S = np.einsum("mc,mnc->nc", W, L[:, B] - muA[:, None, :]) / CA.std(0) * EA.std(0) + lvl
            return macro(np.where(ok[None], S, L[:, B].mean(0)), y[B]) - ref

        res = {"equal pool": np.full((M, 50), 1.0 / M)}
        for name, DD in (("raw", D), ("EB", Dhat)):
            Wl, Wd = np.full((M, 50), 1.0 / M), np.full((M, 50), 1.0 / M)
            for c in np.nonzero(ok)[0]:
                Sg = lw(LA, yA, c)
                sdm = np.sqrt(np.diag(Sg))
                w = np.linalg.solve(Sg, DD[:, c] * sdm)          # LDA on separations in score units
                if w.sum() > 0:
                    Wl[:, c] = w / w.sum()
                wd = DD[:, c] / sdm                              # diagonal: d' / sd
                if wd.sum() > 0:
                    Wd[:, c] = wd / wd.sum()
            res[f"LDA {name}"] = Wl
            res[f"diag {name}"] = Wd
        print("  vs submitted 6: " + "; ".join(f"{k} {score(W):+.4f}" for k, W in res.items()))
        W = res["LDA EB"]
        print(f"  LDA EB weight range {W[:, ok].min():.2f}..{W[:, ok].max():.2f}; LDA raw {res['LDA raw'][:, ok].min():.2f}.."
              f"{res['LDA raw'][:, ok].max():.2f}")


if __name__ == "__main__":
    main()
