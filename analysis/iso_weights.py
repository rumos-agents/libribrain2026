"""Isolated-word rows as their own 'specialist' task: which ensemble / model weights for the holdout's isolated rows?

Data: runs/export/valtest_word20_per50.npz (fetched to analysis/cache/): 20 models on val+test isolated-word windows
(eval_units 'word' mode = 1 s windows around single words in continuous speech; a proxy for truly isolated words).
Model order: old6 (base3, ph3), ph_base_s0/s1, ph_fill_s10..s17, dur1_s0..s3.
1. Candidate ensembles: macro top-10 (tau 1 prior correction) on val / test / pooled.
2. Calibrated global weights per source (stack_ml.fit, simplex, class-balanced NLL, lam by CV): fit on val -> test and
   test -> val, vs old6 and vs the 16-model ensemble.
Usage: python analysis/iso_weights.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402
from stack_ml import LAMS, apply, fit  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
import torch  # noqa: E402

NAMES = ["base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1", "ph_base_s0", "ph_base_s1"] + \
        [f"ph_fill_s{s}" for s in range(10, 18)] + [f"dur1_s{s}" for s in range(4)]


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_word20_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_word20.npz"))
    v50, lens, split = z["v50"], z["lens"], z["split"]
    sc = v50 >= 0
    y = v50[sc].astype(np.int64)
    va = np.repeat(split, lens)[sc] == 1
    L = np.array([lsm(p - lp)[sc] for p in per])
    print(f"isolated-word rows: {len(y)} (val {va.sum()}, test {(~va).sum()})")
    idx = {n: i for i, n in enumerate(NAMES)}
    newph = [idx[n] for n in NAMES[6:16]]
    cands = {"old6": list(range(6)), "old6 + 10 new ph (16)": list(range(16)), "base3": [0, 1, 2], "ph3": [3, 4, 5],
             "ph3 + 10 new ph": [3, 4, 5] + newph, "10 new ph": newph, "old6 + dur4": list(range(6)) + [16, 17, 18, 19],
             "all 20": list(range(20))}
    print(f"{'candidate':24s} pooled   val    test")
    for k, ids in cands.items():
        E = L[ids].mean(0)
        print(f"{k:24s} {macro(E, y):.4f} {macro(E[va], y[va]):.4f} {macro(E[~va], y[~va]):.4f}")
    print("singles: " + ", ".join(f"{n} {macro(L[i], y):.3f}" for i, n in enumerate(NAMES)))
    rng = np.random.default_rng(0)
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    for tag, A in (("val->test", va), ("test->val", ~va)):
        B = ~A
        h = rng.random(len(lens)) < 0.5
        cv = {}
        for lam in LAMS:
            s = []
            for fold in (h, ~h):
                tr, te = fold[grp[A]], ~fold[grp[A]]
                W = fit(L[:, A][:, tr], y[A][tr], lam, False)
                yt = y[A][te]
                cwt = torch.tensor(1.0 / np.maximum(np.bincount(yt, minlength=50), 1))
                s.append(float(torch.nn.functional.cross_entropy(torch.tensor(apply(W, L[:, A][:, te])), torch.tensor(yt), weight=cwt)))
            cv[lam] = np.mean(s)
        lam = min(cv, key=cv.get)
        W = fit(L[:, A], y[A], lam, False)
        S = apply(W, L[:, B])
        r6, r16 = macro(L[:6, B].mean(0), y[B]), macro(L[:16, B].mean(0), y[B])
        top = ", ".join(f"{NAMES[i]} {W[i, 0]:.2f}" for i in np.argsort(-W[:, 0])[:6])
        print(f"{tag}: fitted global weights (lam {lam:g}) {macro(S, y[B]):.4f} vs old6 {r6:.4f} vs 16 {r16:.4f}; top: {top}")


if __name__ == "__main__":
    main()
