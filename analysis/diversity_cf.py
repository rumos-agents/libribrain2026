"""How much validation to sacrifice for disagreement: score noise sigma and score correlation rho between two
submissions as a function of their top-10 disagreement, measured by bootstrap on HOLDOUT-SIZED samples (n rows, whole
chunks) of pooled val+test sentence rows. Families: joint ensemble J, our singles/ensembles, isolated decoder I,
timing-only D, LM context C (combo_parts.npz) and mixtures J + w*X to fill the disagreement range.
Prints per pair: disagreement d, sigma, rho; fits rho = a + b*d. Usage: python analysis/diversity_cf.py [n_rows=480]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm  # noqa: E402
from word_disc import N13  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def top10(S):
    return np.argsort(-S, 1)[:, :10]


def hits(S, y):
    k = np.partition(-S, 9, 1)[:, 9]
    return -S[np.arange(len(y)), y] <= k


def macro_h(h, y):
    return np.mean([h[y == c].mean() for c in np.unique(y)])


def main():
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 480
    cp = np.load(os.path.join(ROOT, "analysis/cache/combo_parts.npz"))
    y, grp = cp["y"].astype(int), cp["grp"]
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    assert (z["v50"][z["v50"] >= 0] == y).all()
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    sc = z["v50"] >= 0
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    S = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13, a)}
    for n in ["ph_fill_s13", "dur1_s0", "emb1_s1"]:
        S[n] = lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
    J = cp["J"]
    z_ = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    C = {"J": J, "I": cp["I"], "D": cp["D"], "C(LM)": cp["C"],
         "old6 ens": np.mean([S[n] for n in N13[:6]], 0), "base3 ens": np.mean([S[n] for n in N13[:3]], 0),
         "single base_s0": S["base_s0"], "single ph1_10p_s0": S["ph1_10p_s0"], "single dur1_s0": S["dur1_s0"],
         "single emb1_s1": S["emb1_s1"]}
    for nm, X in (("D", cp["D"]), ("C(LM)", cp["C"]), ("I", cp["I"])):
        for wt in (0.5, 1.0, 2.0):
            C[f"J+{wt}*{nm}"] = z_(J) + wt * z_(X)
    T = {k: top10(v) for k, v in C.items()}
    H = {k: hits(v, y) for k, v in C.items()}
    chunks = np.unique(grp)
    ro = {c: np.nonzero(grp == c)[0] for c in chunks}
    avg = len(y) / len(chunks)
    rng = np.random.default_rng(0)
    boots = [np.concatenate([ro[c] for c in rng.choice(chunks, int(n_rows / avg))]) for _ in range(400)]
    sc_ = {k: np.array([macro_h(H[k][b], y[b]) for b in boots]) for k in C}
    print(f"holdout-sized samples: ~{n_rows} rows; sigma of one score = " + ", ".join(f"{k} {sc_[k].std():.3f}" for k in ("J", "old6 ens", "single base_s0", "D", "C(LM)")))
    print(f"{'pair':28s} {'disagree':>8s} {'rho':>6s} {'meanJ':>6s} {'mean2':>6s}")
    D_, R_ = [], []
    for k in C:
        if k == "J":
            continue
        d = 1 - np.mean([len(set(p) & set(q)) for p, q in zip(T["J"], T[k])]) / 10
        r = np.corrcoef(sc_["J"], sc_[k])[0, 1]
        D_.append(d); R_.append(r)
        print(f"J vs {k:23s} {d:8.3f} {r:6.3f} {sc_['J'].mean():6.3f} {sc_[k].mean():6.3f}")
    b, a0 = np.polyfit(D_, R_, 1)
    print(f"fit rho = {a0:.3f} {b:+.3f} * disagreement   (rho at d=0: {a0:.2f}; d=0.3: {a0 + 0.3 * b:.2f}; d=0.5: {a0 + 0.5 * b:.2f})")
    np.save(os.path.join(ROOT, "analysis/cache/rho_fit.npy"), np.array([a0, b, np.mean([sc_[k].std() for k in C])]))


if __name__ == "__main__":
    main()
