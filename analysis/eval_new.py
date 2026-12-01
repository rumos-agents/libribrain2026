"""Score auto-exported single models (server runs/export/auto/<name>_per50.npz, fetched to analysis/cache/auto/) on
pooled val+test sentence rows, next to the 17 reference singles: macro top-10 pooled / val / test, first-word and
last-word subsets, plus the gain from adding each model to the submitted 6-model ensemble.
Usage: python analysis/eval_new.py [name ...]   (default: all files in analysis/cache/auto)
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402
from word_disc import N13, N4  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split = z["v50"], z["lens"], z["split"]
    sc = v50 >= 0
    y = v50[sc]
    grp = np.repeat(np.arange(len(lens)), lens)
    pos = np.arange(len(v50)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
    first, last = (pos == 0)[sc], (pos == np.repeat(lens, lens) - 1)[sc]
    isval = (split[grp] == 1)[sc]
    ref = {}
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"]
    for n, p in zip(N13 + N4, list(a) + list(b)):
        ref[n] = lsm(p.astype(np.float64) - lp)[sc]
    names = sys.argv[1:] or sorted(os.path.basename(p)[:-10] for p in glob.glob(os.path.join(ROOT, "analysis/cache/auto/*_per50.npz")))
    new = {}
    for n in names:
        p = np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0]
        assert len(p) == len(v50)
        new[n] = lsm(p.astype(np.float64) - lp)[sc]
    E6 = np.mean([ref[n] for n in N13[:6]], 0)
    row = lambda L: (f"{macro(L, y):.4f} {macro(L[isval], y[isval]):.4f} {macro(L[~isval], y[~isval]):.4f} "
                     f"{macro(L[first], y[first]):.4f} {macro(L[last], y[last]):.4f}")
    print(f"{'model':28s} pooled  val     test    first   last    | 6+model ensemble gain")
    for n, L in list(ref.items()) + [("--- new ---", None)] + list(new.items()):
        if L is None:
            print(n)
            continue
        g = macro((6 * E6 + L) / 7, y) - macro(E6, y) if n not in N13[:6] else float("nan")
        print(f"{n:28s} {row(L)} | {g:+.4f}")


if __name__ == "__main__":
    main()
