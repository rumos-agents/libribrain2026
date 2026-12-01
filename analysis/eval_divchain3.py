"""Evaluate disagreement chain 3 (hit-correlation term, lambda 0.25, seeds 41-50; local export in analysis/cache/auto_local)
against the control seeds of the same recipe (21-24) and chain 1 (soft top-10 overlap, seeds 31-40), on the UNSEEN
val+test recordings (Sherlock1 ses-11/12, Moth 29/30; 4697 scored sentence rows; rows matched by index row gidx).

Per model: macro top-10, Delta vs the main ensemble (ph14 + seed 21), rho = class-weighted correlation of true-word
top-10 hits (the closed form's variable, analysis/rho_vs_hitcorr.py) with the main ensemble; mean pairwise rho per group.
Portfolio: best of K=10 (main + 9 models), sigma 0.05, covariance from the MEASURED rho matrix (controls: 4 models
reused cyclically with the group's mean pairwise rho between copies).
Usage: python analysis/eval_divchain3.py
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
CH3 = [f"p2_s{s}" for s in range(41, 51)]
CH1 = [(f"divtop_s{s}" if s <= 33 else f"p2_s{s}") for s in range(31, 41)]
CTRL = [f"curr_ph_dur_emb_s{s}" for s in (21, 22, 23, 24)]


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    loc = np.load(os.path.join(ROOT, "analysis/cache/auto_local/p2_s41.npz"))
    pos = {g: i for i, g in enumerate(z["gidx"])}
    sel = np.array([pos[g] for g in loc["gidx"]])                 # rows of the reference caches, in local order
    assert (z["v50"][sel] == loc["v50"]).all()
    sc = loc["v50"] >= 0
    y = loc["v50"][sc]
    ref = lambda n: lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64)[sel] - lp)[sc]
    new = lambda n: lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto_local/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    M = {n: lsm(p.astype(np.float64)[sel] - lp)[sc] for n, p in zip(N13[:6], a[:6])}
    fills = ["ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 19)]
    for n in fills + CTRL + CH1:
        M[n] = ref(n)
    for n in CH3:
        M[n] = new(n)
    M["main"] = np.mean([M[n] for n in N13[3:6] + fills + ["curr_ph_dur_emb_s21"]], 0)
    nc = np.bincount(y, minlength=50)[y]
    w2 = (1.0 / nc) ** 2

    def resid(L):
        k = np.partition(-L, 9, 1)[:, 9]
        h = (-L[np.arange(len(y)), y] <= k).astype(float)
        return h - np.array([h[y == c].mean() for c in range(50)])[y]

    E = {n: resid(L) for n, L in M.items()}
    rho = lambda i, j: float(np.sum(w2 * E[i] * E[j]) / np.sqrt(np.sum(w2 * E[i] ** 2) * np.sum(w2 * E[j] ** 2)))
    acc = {n: macro(L, y) for n, L in M.items()}
    print(f"rows {len(y)}; main ensemble {acc['main']:.4f}")
    print(f"{'model':22s} {'acc':>7s} {'Delta':>7s} {'rho main':>8s} {'rho s21':>8s}")
    groups = (("control (plain seeds 21-24)", CTRL), ("chain 1 (soft top-10 overlap)", CH1), ("chain 3 (hit correlation)", CH3))
    for tag, names in groups:
        for n in names:
            print(f"{n:22s} {acc[n]:7.4f} {acc['main'] - acc[n]:7.4f} {rho(n, 'main'):8.3f} {rho(n, 'curr_ph_dur_emb_s21'):8.3f}")
    rng = np.random.default_rng(0)
    print()
    for tag, names in groups:
        pw = np.mean([rho(i, j) for i, j in itertools.combinations(names, 2)])
        use = [names[i % len(names)] for i in range(K - 1)]
        mu = np.r_[0.0, [acc[n] - acc["main"] for n in use]]
        C = np.eye(K)
        for i, j in itertools.combinations(range(K), 2):
            ni, nj = (["main"] + use)[i], (["main"] + use)[j]
            C[i, j] = C[j, i] = pw if ni == nj else rho(ni, nj)
        ev, V = np.linalg.eigh(C)
        C = V @ np.diag(np.clip(ev, 1e-9, None)) @ V.T
        X = (mu[None] + rng.multivariate_normal(np.zeros(K), SIG ** 2 * C, size=DRAWS)).max(1)
        ens = macro(np.mean([M[n] for n in names], 0), y)
        print(f"{tag:32s} mean Delta {np.mean([acc['main'] - acc[n] for n in names]):.4f}  rho main "
              f"{np.mean([rho(n, 'main') for n in names]):.3f}  pairwise rho {pw:.3f}  ensemble of group {ens:.4f} | "
              f"portfolio E[max] {X.mean():+.4f}  median {np.median(X):+.4f}  p90 {np.percentile(X, 90):+.4f}  "
              f"P(> +0.10) {np.mean(X > 0.10):.3f}")


if __name__ == "__main__":
    main()
