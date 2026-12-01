"""Position-group specialists on the 35 held-out recordings (models that did NOT train on them).
Candidates = single OOS models and their equal-weight ensembles by recipe; for R random halvings by RECORDING: pick
the best candidate per group (first / middle / last word of a chunk) on half A, score the routed predictions on half
B (macro top-10) vs the equal-weight ensemble of all OOS models. Also reports which candidates win per group.
Usage: python analysis/route_heldout.py"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

OOS = {"ph_c0": 17, "ph_c1": 18, "dur0": 21, "dur1": 22, "hmatch": 23, "emb0": 25, "emb1": 26}
R = 40


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    Ls, ys, gs, rs = [], [], [], []
    for ri, fn in enumerate(sorted(glob.glob(os.path.join(ROOT, "analysis/cache/heldout_all/sess/*.npz")))):
        z = np.load(fn)
        lens = z["lens"]
        pos = np.arange(len(z["v50"])) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
        g = np.where(pos == 0, 0, np.where(pos == np.repeat(lens, lens) - 1, 2, 1))
        m = z["v50"] >= 0
        Ls.append(np.array([lsm(z["per"][i].astype(np.float64) - lp)[m] for i in OOS.values()]))
        ys.append(z["v50"][m].astype(np.int64))
        gs.append(g[m])
        rs.append(np.full(m.sum(), ri))
    L, y, g, rec = np.concatenate(Ls, 1), np.concatenate(ys), np.concatenate(gs), np.concatenate(rs)
    names = list(OOS)
    C = {n: [i] for i, n in enumerate(names)}
    C.update({"ph pair": [0, 1], "dur pair": [2, 3], "emb pair": [4 + 1, 4 + 2], "all 7": list(range(7)), "ph+dur": [0, 1, 2, 3]})
    E = {k: L[v].mean(0) for k, v in C.items()}
    print(f"{len(np.unique(rec))} recordings, {len(y)} rows; groups first/middle/last: {np.bincount(g)}")
    for gi, gn in enumerate(["first", "middle", "last"]):
        m = g == gi
        print(f"  {gn:6s}: " + ", ".join(f"{k} {macro(E[k][m], y[m]):.3f}" for k in sorted(C, key=lambda k: -macro(E[k][m], y[m]))[:5]))
    gains, picks = [], {0: {}, 1: {}, 2: {}}
    for _ in range(R):
        h = np.random.default_rng(len(gains)).permutation(35)[:17]
        A = np.isin(rec, h)
        B = ~A
        Rt = np.zeros_like(E["all 7"])
        for gi in range(3):
            m = A & (g == gi)
            k = max(C, key=lambda k: macro(E[k][m], y[m]))
            picks[gi][k] = picks[gi].get(k, 0) + 1
            Rt[g == gi] = E[k][g == gi]
        gains.append(macro(Rt[B], y[B]) - macro(E["all 7"][B], y[B]))
    print(f"routing vs equal 'all 7' on the other half: {np.mean(gains):+.4f} (sd {np.std(gains):.4f})")
    for gi, gn in enumerate(["first", "middle", "last"]):
        print(f"  {gn:6s} picks over {R} halvings: {dict(sorted(picks[gi].items(), key=lambda x: -x[1]))}")


if __name__ == "__main__":
    main()
