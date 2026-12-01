"""Evaluate the disagreement-trained chain (soft top-10 overlap, lambda 0.55, hinge 0.604; seeds 31-40) against the
control seeds of the same recipe (seed 21-24, trained without the disagreement term), on pooled val+test sentence rows.

Per model: macro top-10 (pooled / unseen recordings), top-10 disagreement d with the main ensemble (ph14 + seed 21)
and with seed 21, mean pairwise d within each group. Then the closed form portfolio (best of K=10, sigma 0.05,
rho = 0.98 - 1.20 d): main + 9 chain models vs main + 9 control-type models (controls resampled, measured means).
Usage: python analysis/eval_divchain.py
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402
from word_disc import N13  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

SIG, K, DRAWS = 0.05, 10, 200000
CHAIN = {s: (f"divtop_s{s}" if s <= 33 else f"p2_s{s}") for s in range(31, 41)}
CTRL = [f"curr_ph_dur_emb_s{s}" for s in (21, 22, 23, 24)]


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, task = z["v50"], z["lens"], z["task"]
    sc = v50 >= 0
    y = v50[sc]
    un = np.isin(np.repeat(task, lens)[sc], ["Sherlock1", "TheMoth"])
    ld = lambda n: lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    M = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13[:6], a[:6])}
    fills = ["ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 19)]
    for n in fills + CTRL + list(CHAIN.values()):
        M[n] = ld(n)
    main_e = np.mean([M[n] for n in N13[3:6] + fills + ["curr_ph_dur_emb_s21"]], 0)
    T = {n: [set(r) for r in np.argsort(-L, 1)[:, :10]] for n, L in M.items()}
    Tm = [set(r) for r in np.argsort(-main_e, 1)[:, :10]]
    d = lambda A, B: 1 - np.mean([len(x & y_) for x, y_ in zip(A, B)]) / 10
    acc_main = macro(main_e, y)
    print(f"main ensemble (ph14 + seed 21): pooled {acc_main:.4f}, unseen {macro(main_e[un], y[un]):.4f}")
    print(f"{'model':22s} {'pooled':>7s} {'unseen':>7s} {'Delta':>7s} {'d main':>7s} {'d s21':>6s}")
    stats = {}
    for grp, names in (("control", CTRL), ("chain", list(CHAIN.values()))):
        for n in names:
            acc = macro(M[n], y)
            stats[n] = (acc_main - acc, d(T[n], Tm))
            print(f"{n:22s} {acc:7.4f} {macro(M[n][un], y[un]):7.4f} {acc_main - acc:7.4f} {stats[n][1]:7.3f} "
                  f"{d(T[n], T['curr_ph_dur_emb_s21']):6.3f}")
    for grp, names in (("control", CTRL), ("chain", list(CHAIN.values()))):
        pw = [d(T[i], T[j]) for i, j in itertools.combinations(names, 2)]
        print(f"{grp}: mean Delta {np.mean([stats[n][0] for n in names]):.4f}, mean d vs main "
              f"{np.mean([stats[n][1] for n in names]):.3f}, mean pairwise d {np.mean(pw):.3f}")
    rng = np.random.default_rng(0)

    def portfolio(names, pw_d):
        mu = np.r_[0.0, [-stats[n][0] for n in names]]
        C = np.full((K, K), max(0.0, 0.98 - 1.2 * pw_d))
        for i, n in enumerate(names, 1):
            C[0, i] = C[i, 0] = max(0.0, 0.98 - 1.2 * stats[n][1])
        np.fill_diagonal(C, 1.0)
        w, V = np.linalg.eigh(C)
        C = V @ np.diag(np.clip(w, 1e-9, None)) @ V.T
        X = (mu[None] + rng.multivariate_normal(np.zeros(K), SIG ** 2 * C, size=DRAWS)).max(1)
        return X

    chain = list(CHAIN.values())
    pw_chain = np.mean([d(T[i], T[j]) for i, j in itertools.combinations(chain, 2)])
    pw_ctrl = np.mean([d(T[i], T[j]) for i, j in itertools.combinations(CTRL, 2)])
    ctrl9 = [CTRL[i % len(CTRL)] for i in range(K - 1)]          # 9 control-type files: measured controls reused
    print(f"\nportfolio (best of {K}, sigma {SIG}), relative to the main ensemble alone:")
    for tag, names, pw in (("main + 9 chain models", chain[:K - 1], pw_chain),
                           ("main + 9 control-recipe models", ctrl9, pw_ctrl)):
        X = portfolio(names, pw)
        print(f"  {tag:32s} E[max] {X.mean():+.4f}  p10 {np.percentile(X, 10):+.4f}  median {np.median(X):+.4f}  "
              f"p90 {np.percentile(X, 90):+.4f}  P(> +0.10) {np.mean(X > 0.10):.3f}")


if __name__ == "__main__":
    main()
