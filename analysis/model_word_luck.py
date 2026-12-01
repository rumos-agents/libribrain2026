"""Are individual models' per-word abilities REAL (replicate on new sentences) or noise?

For random chunk splits of pooled val+test into halves A/B: per model m and word c, interaction
  I_A[m, c] = AUC_A[m, c] - mean_m AUC_A[:, c]   (advantage over the average model on that word), same for B.
Split-half reliability = correlation of I_A and I_B over all (m, c) pairs (excluding words with < MIN_N rows per half),
plus the correlation restricted to the 'big' interactions. Practical test: per word, the model with the best AUC on A;
its AUC advantage over the 6-model ensemble on B (mean over words) and the macro top-10 of "per-word best-on-A
model scores" (level-free: each model's column centred on A) on B vs the ensemble.
Usage: python analysis/model_word_luck.py [splits=10]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

MIN_N = 15
KS = (0.0, 20.0, 50.0, 100.0, 200.0)
POOL6 = np.arange(6)


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def aucs(S, y):
    out = np.full(50, np.nan)
    for c in range(50):
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 and n0:
            r = np.argsort(np.argsort(S[:, c])) + 1
            out[c] = (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def macro(s, y):
    k = np.partition(-s, 9, 1)[:, 9]
    h = -s[np.arange(len(y)), y] <= k
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def main():
    splits = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens = z["v50"], z["lens"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    sc = v50 >= 0
    y = v50[sc]
    L = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])      # [M, n, 50]
    E = lsm(L[:6].mean(0))
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    rng = np.random.default_rng(0)
    rel, rel_big, gain_auc, top_ens, top_pick = [], [], [], [], []
    wres = {}
    for _ in range(splits):
        h = rng.random(len(lens)) < 0.5
        A, B = h[grp], ~h[grp]
        okw = np.array([((y[A] == c).sum() >= MIN_N) and ((y[B] == c).sum() >= MIN_N) for c in range(50)])
        AA = np.array([aucs(Lm[A], y[A]) for Lm in L])
        AB = np.array([aucs(Lm[B], y[B]) for Lm in L])
        IA = AA - np.nanmean(AA, 0)
        IB = AB - np.nanmean(AB, 0)
        xa, xb = IA[:, okw].ravel(), IB[:, okw].ravel()
        rel.append(np.corrcoef(xa, xb)[0, 1])
        big = np.abs(xa) > np.percentile(np.abs(xa), 90)
        rel_big.append(np.corrcoef(xa[big], xb[big])[0, 1])
        eB = aucs(E[B], y[B])
        best = np.nanargmax(np.where(okw[None], AA, -np.inf), 0)
        gain_auc.append(np.nanmean([AB[best[c], c] - eB[c] for c in range(50) if okw[c]]))
        # level-free per-word model choice: for word c use model best[c]'s column (centred on A) + ensemble level
        S = E[B].copy()
        for c in range(50):
            if okw[c]:
                m = best[c]
                S[:, c] = L[m][B][:, c] - L[m][A][:, c].mean() + E[A][:, c].mean()
        top_ens.append(macro(E[B], y[B]))
        top_pick.append(macro(S, y[B]))
        # weighted (not picked): per word, softmax(k * I_A[:, c]) over models, level-free columns
        for k in KS:
            S2 = E[B].copy()
            for c in range(50):
                if not okw[c]:
                    continue
                for pool, tag in ((POOL6, "6"), (np.arange(len(L)), "all")):
                    pass
            for tag, pool in (("6", POOL6), ("all", np.arange(len(L)))):
                S2 = E[B].copy()
                for c in range(50):
                    if not okw[c]:
                        continue
                    ia = IA[pool, c]
                    w = np.exp(k * (ia - ia.max()))
                    w /= w.sum()
                    col = sum(wi * (L[m][B][:, c] - L[m][A][:, c].mean()) for wi, m in zip(w, pool))
                    S2[:, c] = col + E[A][:, c].mean()
                wres.setdefault((tag, k), []).append(macro(S2, y[B]) - macro(E[B], y[B]))
    rel, rel_big = np.array(rel), np.array(rel_big)
    print(f"split-half reliability of model x word AUC advantages: r = {rel.mean():+.3f} (sd {rel.std():.3f}); "
          f"top-10% largest advantages on A: r = {rel_big.mean():+.3f}")
    print(f"best-on-A model per word, AUC advantage over the ensemble on B: {np.mean(gain_auc):+.4f} (sd {np.std(gain_auc):.4f})")
    d = np.array(top_pick) - np.array(top_ens)
    print(f"per-word best-on-A model instead of ensemble, macro top-10 on B: {np.mean(top_pick):.4f} vs {np.mean(top_ens):.4f} "
          f"(gain {d.mean():+.4f}, sd {d.std():.4f})")
    _report(wres)


def _report(wres):
    for (tag, k), v in sorted(wres.items()):
        v = np.array(v)
        print(f"per-word WEIGHTED ensemble (pool {tag:>3s}, temperature k={k:>5.0f}): top-10 gain on B {v.mean():+.4f} (sd {v.std():.4f})")


if __name__ == "__main__":
    main()
