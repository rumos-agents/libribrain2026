"""Spliced (isolation-processed) validation words: old6 vs 16 (old6 + 10 new ph) vs the expert vs 16 + expert, with a
paired bootstrap over sentence units (differences vs old6 and vs 16). Usage: python analysis/iso_compare.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iso_expert import OLD6, ROOT, SFREQ, W, Splicer, load, lsm, run  # noqa: E402
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import Index  # noqa: E402

NEW = ["server_runs/ph2x/ph_base_s0/best.pt", "server_runs/ph2x/ph_base_s1/best.pt"] + \
      [f"server_runs/fill/ph_fill_s{s}/best.pt" for s in range(10, 18)]


def hits(S, y):
    k = np.partition(-S, 9, 1)[:, 9]
    return -S[np.arange(len(y)), y] <= k


def macro_h(h, y):
    return np.mean([h[y == c].mean() for c in np.unique(y)])


def main():
    mmd = os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd) if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    w = ix.w
    sp = Splicer(ix, np.random.default_rng(0))
    va = np.nonzero((w["split"] == 1) & ((w["onset"] * SFREQ + W) < ix.n_samples[w["sess"]]) & (w["v50"] >= 0))[0]
    vex = [sp.example(i) for i in va]
    y = w["v50"][va]
    unit = w["unit"][va]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[x] for x in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    L = {}
    for p in OLD6 + NEW + [os.path.join(ROOT, "analysis/cache/iso_expert/expert.pt"), os.path.join(ROOT, "server_runs/curr2/curr_ph_s20/best.pt")]:
        m, _ = load(p)
        L[p] = lsm(run(m, vex) - lp)
        print(f"  {p.split('/')[-2]:14s} {macro_h(hits(L[p], y), y):.4f}", flush=True)
    ex = os.path.join(ROOT, "analysis/cache/iso_expert/expert.pt")
    E = {"old6": np.mean([L[p] for p in OLD6], 0), "16": np.mean([L[p] for p in OLD6 + NEW], 0), "expert": L[ex],
         "16+expert": np.mean([L[p] for p in OLD6 + NEW + [ex]], 0)}
    H = {k: hits(v, y) for k, v in E.items()}
    print(f"spliced val words: {len(y)} rows, {len(np.unique(unit))} sentence units")
    for k in E:
        print(f"  {k:10s} {macro_h(H[k], y):.4f}")
    U = np.unique(unit)
    ro = {u: np.nonzero(unit == u)[0] for u in U}
    rng = np.random.default_rng(0)
    D = {("expert", "old6"): [], ("expert", "16"): [], ("16", "old6"): [], ("16+expert", "16"): []}
    for _ in range(500):
        bi = np.concatenate([ro[u] for u in rng.choice(U, len(U))])
        for (a, b) in D:
            D[(a, b)].append(macro_h(H[a][bi], y[bi]) - macro_h(H[b][bi], y[bi]))
    for (a, b), d in D.items():
        d = np.array(d)
        print(f"  {a} - {b}: {macro_h(H[a], y) - macro_h(H[b], y):+.4f} (bootstrap sd {d.std():.4f}, z {(macro_h(H[a], y) - macro_h(H[b], y)) / d.std():.1f})")


if __name__ == "__main__":
    main()
