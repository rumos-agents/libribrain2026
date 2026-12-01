"""Derive the disagreement weight lambda* of the training loss  L = CE + lambda * A  from the closed-form portfolio gain.

Closed form (best-of-K, one extra file vs the main pick): G(Delta, d) = theta*phi(Delta/theta) - Delta*Phi(-Delta/theta),
theta = sigma*sqrt(2(1-rho)), rho = R0 - R1*d.  Linearised at a target (Delta0, d0):
  dG/dDelta = -Phi(-Delta0/theta),  dG/dd = phi(Delta0/theta) * dtheta/dd,  dtheta/dd = sigma*R1/sqrt(2(1-rho)).
Training quantities: A = mean over rows of sum_c p(c) p_ref(c) (soft agreement, 50-way, prior-corrected),
CE = class-balanced NLL of the true word (50-way, prior-corrected). Calibrated on pooled val+test exports:
  Delta  ~ c1 * CE  + const   (across single models: top-10 balanced-accuracy deficit vs CE)
  d      ~ c0 - c2 * A        (across model pairs: top-10 disagreement vs soft agreement)
=> minimising -G  <=>  minimising  CE + lambda* A,  lambda* = (dG/dd * c2) / (-dG/dDelta * c1).
Usage: python analysis/derive_div_loss.py
"""
import itertools
import json
import os
import sys
from math import erf, exp, pi, sqrt

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402
from word_disc import N13  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

SIGMA, R0, R1 = 0.05, 0.98, 1.20
TEMP = 0.5
TARGETS = [(0.010, 0.15), (0.020, 0.25), (0.020, 0.30), (0.030, 0.35)]


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    sc = z["v50"] >= 0
    y = z["v50"][sc].astype(int)
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    M = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13, a)}
    names = ["ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 19)] + [f"dur1_s{s}" for s in range(4)] + \
            ["emb1_s1", "curr_ph_s20", "curr_ph_dur_emb_s21"]
    for n in names:
        p = os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz")
        if os.path.exists(p):
            M[n] = lsm(np.load(p)["per"][0].astype(np.float64) - lp)[sc]
    w_cls = 1.0 / np.bincount(y, minlength=50)[y]
    ce = {n: float(np.sum(-L[np.arange(len(y)), y] * w_cls) / w_cls.sum()) for n, L in M.items()}
    acc = {n: macro(L, y) for n, L in M.items()}
    ns = list(M)
    c1 = -np.polyfit([ce[n] for n in ns], [acc[n] for n in ns], 1)[0]          # d(deficit)/d(CE) = -d(acc)/d(CE)
    print(f"{len(ns)} single models: accuracy vs class-balanced CE slope -> c1 = dDelta/dCE = {c1:.3f} "
          f"(corr {np.corrcoef([ce[n] for n in ns], [acc[n] for n in ns])[0, 1]:+.2f})")
    T = {n: set_rows(L) for n, L in M.items()}
    Z = {n: (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-9) for n, L in M.items()}
    SOFT = {}
    for n, L in M.items():
        t10 = np.partition(-L, 9, 1)[:, 9:10]
        SOFT[n] = 1 / (1 + np.exp(-(L + t10) / TEMP))          # soft top-10 membership
    meas = {"prob dot": {}, "logit corr": {}, "soft top10": {}}
    P = {n: np.exp(L) for n, L in M.items()}
    pairs = list(itertools.combinations(ns, 2))
    dv = np.array([1 - float(np.mean([len(a_ & b_) for a_, b_ in zip(T[i], T[j])])) / 10 for i, j in pairs])
    for i, j in pairs:
        meas["prob dot"][(i, j)] = float(np.mean(np.sum(P[i] * P[j], 1)))
        meas["logit corr"][(i, j)] = float(np.mean(np.sum(Z[i] * Z[j], 1) / 50))
        meas["soft top10"][(i, j)] = float(np.mean(np.sum(SOFT[i] * SOFT[j], 1) / 10))
    best = None
    for k, mv in meas.items():
        A_ = np.array([mv[q] for q in pairs])
        r = np.corrcoef(A_, dv)[0, 1]
        sl, ic_ = np.polyfit(A_, dv, 1)
        print(f"  agreement '{k}': corr with top-10 disagreement {r:+.2f}; d = {ic_:.3f} {sl:+.3f} * A")
        if best is None or r < best[1]:
            best = (k, r, -sl, ic_)
    meas_name, _, c2, ic = best
    print(f"-> using '{meas_name}' as the loss's agreement term A (c2 = -dd/dA = {c2:.3f})")
    print(f"\nlambda* for L = CE + lambda * A  (sigma {SIGMA}):")
    for D0, d0 in TARGETS:
        rho = R0 - R1 * d0
        th = SIGMA * sqrt(2 * (1 - rho))
        dG_dD = -Phi(-D0 / th)
        dG_dd = phi(D0 / th) * SIGMA * R1 / sqrt(2 * (1 - rho))
        lam = dG_dd * c2 / (-dG_dD * c1)
        A0 = (ic - d0) / c2
        print(f"  target Delta {D0:.3f}, d {d0:.2f} (rho {rho:.2f}, A ~ {A0:.3f}): exchange rate {dG_dd / -dG_dD:.3f} "
              f"accuracy per unit d  ->  lambda* = {lam:.3f}")


def set_rows(L):
    return [set(r) for r in np.argsort(-L, 1)[:, :10]]


if __name__ == "__main__":
    main()
