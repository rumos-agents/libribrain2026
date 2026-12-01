"""Group specialists: route each position group (first / middle / last word of the chunk) to the ensemble that is
best for it on the FITTING split, score the routed predictions on the OTHER split (val->test, test->val), vs fixed
ensembles. Usage: python analysis/route_groups.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402
from word_disc import N13  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
lp = np.log(f / f.sum())
z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
v50, lens, task, split = z["v50"], z["lens"], z["task"], z["split"]
sc = v50 >= 0
y = v50[sc]
a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
M = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13[:6], a[:6])}
NEW = ["ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 18)]
DUR = [f"dur1_s{s}" for s in range(4)]
for n in NEW + DUR:
    M[n] = lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
pos = (np.arange(len(v50)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens))[sc]
L_ = np.repeat(lens, lens)[sc]
grp = np.where(pos == 0, 0, np.where(pos == L_ - 1, 2, 1))
GN = ["first", "middle", "last"]
va = np.repeat(split, lens)[sc] == 1
un = np.isin(np.repeat(task, lens)[sc], ["Sherlock1", "TheMoth"])
C = {"old6": N13[:6], "16": N13[:6] + NEW, "ph3": N13[3:6], "base3": N13[:3], "10 new ph": NEW, "ph3+10new": N13[3:6] + NEW,
     "dur4": DUR, "old6+dur4": N13[:6] + DUR}
E = {k: np.mean([M[n] for n in v], 0) for k, v in C.items()}
for tag, A in (("val->test", va), ("test->val", ~va)):
    B = ~A
    choice = []
    for gi in range(3):
        m = A & (grp == gi)
        choice.append(max(C, key=lambda k: macro(E[k][m], y[m])))
    R = np.zeros_like(E["old6"])
    for gi, k in enumerate(choice):
        R[grp == gi] = E[k][grp == gi]
    line = f"{tag}: routing {dict(zip(GN, choice))} -> {macro(R[B], y[B]):.4f} (unseen rows {macro(R[B & un], y[B & un]):.4f})"
    for k in ("old6", "16"):
        line += f" | {k} {macro(E[k][B], y[B]):.4f} ({macro(E[k][B & un], y[B & un]):.4f})"
    print(line)
    for gi in range(3):
        mA, mB = A & (grp == gi), B & (grp == gi)
        rk = sorted(C, key=lambda k: -macro(E[k][mA], y[mA]))[:3]
        print(f"   {GN[gi]:6s} fit-split top3: " + ", ".join(f"{k} {macro(E[k][mA], y[mA]):.3f}" for k in rk)
              + f" | same on other split: " + ", ".join(f"{k} {macro(E[k][mB], y[mB]):.3f}" for k in rk))
