"""Which side of per-word specialisation carries the weighted-ensemble gain, and does it hold val -> test?

Same setup as model_word_luck.py (17 models, level-free per-word weighted columns, macro top-10 on the other half vs
the submitted 6-model ensemble). Weight of model m on word c, with I = AUC advantage on the tuning half:
  both: exp(k*I)          neg: exp(k*min(I,0)) (only mute below-average models)
  pos : exp(k*max(I,0))   (only boost above-average models)
Evaluation: SPLITS random chunk halvings, plus tune-on-val/score-on-test and tune-on-test/score-on-val.
Usage: python analysis/word_luck_sides.py [splits=20]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import MIN_N, ROOT, aucs, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

import json  # noqa: E402

KS = (50.0, 100.0)
SIDES = {"both": lambda i: i, "neg": lambda i: np.minimum(i, 0), "pos": lambda i: np.maximum(i, 0)}


def gains(L, E, y, A, B):
    okw = np.array([((y[A] == c).sum() >= MIN_N) and ((y[B] == c).sum() >= MIN_N) for c in range(50)])
    AA = np.array([aucs(Lm[A], y[A]) for Lm in L])
    IA = AA - np.nanmean(AA, 0)
    ref = macro(E[B], y[B])
    LA = np.array([Lm[A].mean(0) for Lm in L])                       # [M, 50] column means on the tuning half
    LB = L[:, B]                                                     # [M, nB, 50]
    out = {}
    for side, f in SIDES.items():
        for k in KS:
            w = np.exp(k * (f(IA) - np.nanmax(f(IA), 0)))
            w /= w.sum(0)
            S = np.einsum("mc,mnc->nc", w, LB - LA[:, None]) + E[A].mean(0)
            S = np.where(okw[None], S, E[B])
            out[(side, k)] = macro(S, y[B]) - ref
    return out


def main():
    splits = int(sys.argv[1]) if len(sys.argv) > 1 else 20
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
    E = lsm(L[:6].mean(0))
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    rng = np.random.default_rng(0)
    rand = {}
    for _ in range(splits):
        h = rng.random(len(lens)) < 0.5
        for key, v in gains(L, E, y, h[grp], ~h[grp]).items():
            rand.setdefault(key, []).append(v)
    isval = (split == 1)[grp]
    vt, tv = gains(L, E, y, isval, ~isval), gains(L, E, y, ~isval, isval)
    print(f"top-10 gain vs submitted 6-model ensemble ({splits} random halvings: mean (sd); then val->test, test->val)")
    for key in rand:
        r = np.array(rand[key])
        print(f"  {key[0]:4s} k={key[1]:>4.0f}: random {r.mean():+.4f} ({r.std():.4f})   val->test {vt[key]:+.4f}   test->val {tv[key]:+.4f}")


if __name__ == "__main__":
    main()
