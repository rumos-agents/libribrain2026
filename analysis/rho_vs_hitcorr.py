"""Is the private-score correlation rho of two submissions equal to the class-weighted correlation of their hits on
the true word (analytic, no empirical d -> rho fit)?

For model pairs on pooled val+test sentence rows: (1) rho_boot = correlation of macro top-10 scores over bootstrap
samples of whole chunks, holdout-private-sized (~672 rows); (2) rho_hit = sum w_i^2 e1_i e2_i / sqrt(sum w_i^2 e1_i^2 *
sum w_i^2 e2_i^2) with w_i = 1 / n_class(i) (macro weights) and e = hit minus its class mean. Also the old proxy d.
Usage: python analysis/rho_vs_hitcorr.py
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm  # noqa: E402
from word_disc import N13  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def hits(S, y):
    k = np.partition(-S, 9, 1)[:, 9]
    return (-S[np.arange(len(y)), y] <= k).astype(float)


def macro_h(h, y):
    return np.mean([h[y == c].mean() for c in np.unique(y)])


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens = z["v50"], z["lens"]
    sc = v50 >= 0
    y = v50[sc]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    ld = lambda n: lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    M = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13[:6], a[:6])}
    for n in ["ph_fill_s13", "ph_fill_s14", "curr_ph_dur_emb_s21", "curr_ph_dur_emb_s22", "p2_s34", "p2_s40", "divtop_s31"]:
        M[n] = ld(n)
    M["ens_old6"] = np.mean([M[n] for n in N13[:6]], 0)
    H = {n: hits(L, y) for n, L in M.items()}
    T = {n: [set(r) for r in np.argsort(-L, 1)[:, :10]] for n, L in M.items()}
    nc = np.bincount(y, minlength=50)[y]
    w = 1.0 / nc
    cls_mean = lambda h: np.array([h[y == c].mean() for c in range(50)])[y]
    E = {n: h - cls_mean(h) for n, h in H.items()}
    chunks = np.unique(grp)
    ro = {c: np.nonzero(grp == c)[0] for c in chunks}
    rng = np.random.default_rng(0)
    nch = int(672 / (len(y) / len(chunks)))
    boots = [np.concatenate([ro[c] for c in rng.choice(chunks, nch)]) for _ in range(500)]
    S = {n: np.array([macro_h(H[n][b], y[b]) for b in boots]) for n in M}
    pairs = list(itertools.combinations(list(M), 2))
    rb, rh, dd = [], [], []
    print(f"{'pair':44s} {'rho_boot':>8s} {'rho_hit':>8s} {'d':>6s}")
    for i, j in pairs:
        r_b = np.corrcoef(S[i], S[j])[0, 1]
        r_h = np.sum(w ** 2 * E[i] * E[j]) / np.sqrt(np.sum(w ** 2 * E[i] ** 2) * np.sum(w ** 2 * E[j] ** 2))
        d = 1 - np.mean([len(x & q) for x, q in zip(T[i], T[j])]) / 10
        rb.append(r_b); rh.append(r_h); dd.append(d)
        print(f"{i + ' / ' + j:44s} {r_b:8.3f} {r_h:8.3f} {d:6.3f}")
    rb, rh, dd = map(np.array, (rb, rh, dd))
    print(f"\n{len(pairs)} pairs: rho_boot vs rho_hit: corr {np.corrcoef(rb, rh)[0, 1]:+.3f}, mean abs diff "
          f"{np.mean(np.abs(rb - rh)):.3f}, mean diff {np.mean(rb - rh):+.3f}; old proxy 0.98-1.2d: mean abs diff "
          f"{np.mean(np.abs(rb - (0.98 - 1.2 * dd))):.3f}")


if __name__ == "__main__":
    main()
