"""75%-split variants vs the ph_frac75 controls on val+test (macro top-10): pooled, val, test, unseen-recording rows
(Sherlock + TheMoth). Usage: python analysis/f75_compare.py variant_s0,variant_s1 [...more groups]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
lp = np.log(f / f.sum())
z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
v50, lens, task, split = z["v50"], z["lens"], z["task"], z["split"]
sc = v50 >= 0
y = v50[sc]
un = np.isin(np.repeat(task, lens)[sc], ["Sherlock1", "TheMoth"])
va = np.repeat(split, lens)[sc] == 1
ld = lambda n: lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
ctrl = [ld(n) for n in ("ph_frac75_s0", "ph_frac75_s1")]
for g in sys.argv[1:]:
    V = [ld(n) for n in g.split(",")]
    out = []
    for tag, m in (("pooled", np.ones(len(y), bool)), ("val", va), ("test", ~va), ("unseen", un)):
        c = np.mean([macro(L[m], y[m]) for L in ctrl])
        v = [macro(L[m], y[m]) for L in V]
        out.append(f"{tag} {np.round(v, 4)} {np.mean(v) - c:+.4f}")
    print(f"{g}: " + " | ".join(out))
