"""Does any single model discriminate certain words vastly better? Per-word AUC (score of word c on rows whose true
word is c vs all other rows) for every single model on pooled val+test sentence rows, vs the submitted 6-model ensemble.
Reports, per word: best single model and its AUC margin over the ensemble with a bootstrap SD (rows resampled by chunk),
and whether model-type effects replicate across seeds (base seeds vs phoneme seeds). Usage: python analysis/word_disc.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

N13 = ["base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1", "f0_base_s0", "f0_ph1_s0", "f0_base_s1",
       "f1_base_s0", "f1_ph1_s0", "f1_base_s1", "big14k"]
N4 = ["emb1_s0", "control", "aux51", "wsd"]


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def aucs(S, y):
    """per-word AUC for score matrix S [n, 50]"""
    out = np.zeros(50)
    for c in range(50):
        pos = y == c
        r = np.argsort(np.argsort(S[:, c])) + 1
        n1, n0 = pos.sum(), (~pos).sum()
        out[c] = (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
    return out


def main():
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens = z["v50"], z["lens"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    sc = v50 >= 0
    y = v50[sc]
    names = N13 + N4
    L = [lsm(p - lp)[sc] for p in list(a) + list(b)]
    E = lsm(np.mean(L[:6], 0))
    A = np.array([aucs(Li, y) for Li in L])                  # [models, 50]
    Ae = aucs(E, y)
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    chunks = np.unique(grp)
    rows_of = {c: np.nonzero(grp == c)[0] for c in chunks}
    rng = np.random.default_rng(0)
    best = A.argmax(0)
    margin = A.max(0) - Ae
    sds = np.zeros(50)
    for c in range(50):                                      # bootstrap SD of (best model AUC - ensemble AUC)
        dd = []
        for _ in range(100):
            bi = np.concatenate([rows_of[k] for k in rng.choice(chunks, len(chunks))])
            yy = y[bi]
            pos = yy == c
            if pos.sum() < 2:
                continue
            def au(s):
                r = np.argsort(np.argsort(s)) + 1
                n1, n0 = pos.sum(), (~pos).sum()
                return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            dd.append(au(L[best[c]][bi, c]) - au(E[bi, c]))
        sds[c] = np.std(dd)
    print(f"ensemble AUC: median over words {np.nanmedian(Ae):.3f}; best single model beats the ensemble on {int((margin > 0).sum())} words")
    print(f"{'word':8s} {'n':>5s} {'ens AUC':>7s} {'best model':>12s} {'its AUC':>7s} {'margin':>7s} {'sd':>6s} {'z':>5s}")
    for c in np.argsort(-margin)[:12]:
        print(f"{VOCAB50_NORM[c]:8s} {(y == c).sum():5d} {Ae[c]:7.3f} {names[best[c]]:>12s} {A[best[c], c]:7.3f} {margin[c]:+7.3f} {sds[c]:6.3f} {margin[c] / (sds[c] + 1e-9):+5.1f}")
    zs = margin / (sds + 1e-9)
    print(f"words where the best single model beats the ensemble by > 2 SD: {int((zs > 2).sum())} of 50 "
          f"(expected by chance when picking the best of {len(names)} models: several)")
    base, ph = A[[0, 1, 2, 6, 8, 9, 11]], A[[3, 4, 5, 7, 10]]       # model-type effect, replicated across seeds?
    d_type = ph.mean(0) - base.mean(0)
    se_type = np.sqrt(ph.var(0, ddof=1) / len(ph) + base.var(0, ddof=1) / len(base))
    zt = d_type / (se_type + 1e-9)
    o = np.argsort(-np.abs(zt))[:8]
    print("phoneme-vs-base AUC across SEEDS (7 base vs 5 phoneme models), largest |z|: "
          + ", ".join(f"{VOCAB50_NORM[c]} {d_type[c]:+.3f} (z {zt[c]:+.1f})" for c in o))
    print(f"seed-to-seed AUC spread within base models: median SD over words {np.median(base.std(0, ddof=1)):.3f}")


if __name__ == "__main__":
    main()
