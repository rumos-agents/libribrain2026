"""Weaknesses of an ensemble: leave-one-out member contributions and subgroup scores (val+test sentence rows).
Usage: python analysis/ens_weak.py"""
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
v50, lens, task, split, g = z["v50"], z["lens"], z["task"], z["split"], z["gidx"]
sc = v50 >= 0
y = v50[sc]
a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
M = {n: lsm(p.astype(np.float64) - lp)[sc] for n, p in zip(N13[:6], a[:6])}
for n in ["ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 18)]:
    M[n] = lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
un = np.isin(np.repeat(task, lens)[sc], ["Sherlock1", "TheMoth"])
pos = (np.arange(len(v50)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens))[sc]
L_ = np.repeat(lens, lens)[sc]
zi = np.load(os.path.join(ROOT, "data/index/index.npz"))
gap = (zi["onset"][g] - (zi["onset"] + zi["dur"])[np.maximum(g - 1, 0)])[sc]
du = zi["dur"][g][sc]


def score(names, m=None):
    E = np.mean([M[n] for n in names], 0)
    m = np.ones(len(y), bool) if m is None else m
    return macro(E[m], y[m])


for ens_name, mem in (("submitted 6", N13[:6]), ("16", N13[:6] + [n for n in M if n not in N13])):
    full, fu = score(mem), score(mem, un)
    print(f"{ens_name}: pooled {full:.4f}, unseen {fu:.4f}. Leave-one-out (drop member -> change; + = member hurts):")
    print("   " + ", ".join(f"{n} {score([x for x in mem if x != n]) - full:+.4f}/{score([x for x in mem if x != n], un) - fu:+.4f}" for n in mem))
subs = {"first word": pos == 0, "middle": (pos > 0) & (pos < L_ - 1), "last word": pos == L_ - 1,
        "gap>=.3s before": (pos > 0) & (gap >= .3), "short <.15s": du < .15, "long >=.25s": du >= .25,
        "Sherlock": np.repeat(task, lens)[sc] == "Sherlock1", "TheMoth": np.repeat(task, lens)[sc] == "TheMoth",
        "TIMIT": np.repeat(task, lens)[sc] == "TIMIT"}
S6, S16 = N13[:6], N13[:6] + [n for n in M if n not in N13]
print("subgroup macro top-10: " + " | ".join(f"{k} {score(S6, m):.3f}->{score(S16, m):.3f}" for k, m in subs.items()))
E = np.mean([M[n] for n in S6], 0)
k10 = np.partition(-E, 9, 1)[:, 9]
hit = -E[np.arange(len(y)), y] <= k10
pw = np.array([hit[y == c].mean() for c in range(50)])
o = np.argsort(pw)
print("weakest words (submitted 6): " + ", ".join(f"{VOCAB50_NORM[c]} {pw[c]:.2f} (n{(y == c).sum()})" for c in o[:12]))
