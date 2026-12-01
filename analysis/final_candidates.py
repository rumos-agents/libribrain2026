"""Candidate final ensembles (equal-weight mean of prior-corrected 50-way log-softmax, tau 1) on pooled val+test:
macro top-10 pooled / val / test / unseen-recording rows (Sherlock + TheMoth). Members: the submitted 6 (refs) +
full-data auto exports (analysis/cache/auto). Usage: python analysis/final_candidates.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402
from word_disc import N13, N4  # noqa: E402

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
a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"]
M = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13 + N4, list(a) + list(b))}
for fn in sorted(os.listdir(os.path.join(ROOT, "analysis/cache/auto"))):
    n = fn[:-10]
    if fn.endswith("_per50.npz") and not n.startswith(("f75_", "ph_frac75")):
        M[n] = lsm(np.load(os.path.join(ROOT, "analysis/cache/auto", fn))["per"][0].astype(np.float64) - lp)[sc]
S6 = N13[:6]
dur = sorted(n for n in M if n.startswith("dur1_"))
cands = {
    "submitted 6": S6,
    "6 + dur seeds": S6 + dur,
    "dur seeds only": dur,
    "ph3 + dur": N13[3:6] + dur,
    "base3 + dur": N13[:3] + dur,
    "6 + dur + emb1 (2)": S6 + dur + ["emb1_s0", "emb1_s1"],
    "6 + ph_base (2)": S6 + ["ph_base_s0", "ph_base_s1"],
    "6 + dur + ph_base": S6 + dur + ["ph_base_s0", "ph_base_s1"],
    "ph3 + ph_base + dur": N13[3:6] + ["ph_base_s0", "ph_base_s1"] + dur,
    "6 + all new ph": S6 + ["ph_base_s0", "ph_base_s1"] + sorted(n for n in M if n.startswith("ph_fill")),
    "all ph full-data": N13[3:6] + ["ph_base_s0", "ph_base_s1"] + sorted(n for n in M if n.startswith("ph_fill")),
    "all full-data (no fold)": S6 + ["big14k"] + [n for n in M if n not in N13 and n not in ("control",)],
}
print(f"dur members present: {dur}")
print(f"{'candidate':26s} {'n':>3s} {'pooled':>7s} {'val':>7s} {'test':>7s} {'unseen':>7s}")
for k, mem in cands.items():
    mem = [m for m in mem if m in M]
    E = np.mean([M[m] for m in mem], 0)
    print(f"{k:26s} {len(mem):3d} {macro(E, y):.4f} {macro(E[va], y[va]):.4f} {macro(E[~va], y[~va]):.4f} {macro(E[un], y[un]):.4f}")
