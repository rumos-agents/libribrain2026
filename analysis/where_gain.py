"""Where does a new model gain? Per-row top-10 hits of MODEL vs a reference group (mean hit rate of its singles), in
subgroups: position in chunk, pause before the word, word duration, corpus, and per word. Chunk-bootstrap SDs.
Usage: python analysis/where_gain.py MODEL [ref=ctrl|all]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm  # noqa: E402
from word_disc import N13, N4  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

REFS = {"ctrl": ["control", "aux51", "wsd", "emb1_s0"], "all": N13 + N4}


def hits(L, y):
    k = np.partition(-L, 9, 1)[:, 9]
    return (-L[np.arange(len(y)), y] <= k).astype(float)


def main():
    name, refn = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "ctrl")
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, gidx, task = z["v50"], z["lens"], z["gidx"], z["task"]
    zi = np.load(os.path.join(ROOT, "data/index/index.npz"))
    on, du = zi["onset"][gidx], zi["dur"][gidx]
    prev_end = np.r_[np.nan, (zi["onset"] + zi["dur"])[gidx - 1][1:]]
    gap = on - (zi["onset"] + zi["dur"])[np.maximum(gidx - 1, 0)]
    pos = np.arange(len(v50)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
    grp = np.repeat(np.arange(len(lens)), lens)
    sc = v50 >= 0
    y = v50[sc]
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"]
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"]
    ref = dict(zip(N13 + N4, list(a) + list(b)))
    hr = np.mean([hits(lsm(ref[n].astype(np.float64) - lp)[sc], y) for n in REFS[refn]], 0)
    p = np.load(os.path.join(ROOT, f"analysis/cache/auto/{name}_per50.npz"))["per"][0]
    hm = hits(lsm(p.astype(np.float64) - lp)[sc], y)
    d = hm - hr
    g = grp[sc]
    chunks = np.unique(g)
    rows_of = np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g, minlength=len(lens)))[:-1])
    rng = np.random.default_rng(0)
    boots = [np.concatenate([rows_of[c] for c in rng.choice(chunks, len(chunks))]) for _ in range(200)]
    L_ = np.repeat(lens, lens)[sc]
    subsets = {
        "all": np.ones(len(y), bool),
        "first word": pos[sc] == 0, "middle": (pos[sc] > 0) & (pos[sc] < L_ - 1), "last word": pos[sc] == L_ - 1,
        "gap<0.05s (not first)": (pos[sc] > 0) & (gap[sc] < 0.05), "gap .05-.15": (pos[sc] > 0) & (gap[sc] >= .05) & (gap[sc] < .15),
        "gap .15-.3": (pos[sc] > 0) & (gap[sc] >= .15) & (gap[sc] < .3), "gap>=.3": (pos[sc] > 0) & (gap[sc] >= .3),
        "dur<0.15s": du[sc] < .15, "dur .15-.25": (du[sc] >= .15) & (du[sc] < .25), "dur>=.25": du[sc] >= .25,
    }
    for t in np.unique(task):
        subsets[f"corpus {t}"] = np.repeat(task, lens)[sc] == t
    print(f"{name} vs mean of {refn} singles ({len(REFS[refn])}); top-10 hit-rate difference (row-weighted), boot SD")
    for k, m in subsets.items():
        if m.sum() < 50:
            continue
        bs = [d[bi][m[bi]].mean() for bi in boots if m[bi].any()]
        print(f"  {k:24s} n={m.sum():5d}  ref {hr[m].mean():.3f}  {name} {hm[m].mean():.3f}  diff {d[m].mean():+.3f} (sd {np.std(bs):.3f}, z {d[m].mean() / (np.std(bs) + 1e-9):+.1f})")
    pw = np.array([d[y == c].mean() for c in range(50)])
    nw = np.array([(y == c).sum() for c in range(50)])
    o = np.argsort(pw)
    print("  per word, largest gains: " + ", ".join(f"{VOCAB50_NORM[c]} {pw[c]:+.2f} (n{nw[c]})" for c in o[::-1][:8]))
    print("  per word, largest losses: " + ", ".join(f"{VOCAB50_NORM[c]} {pw[c]:+.2f} (n{nw[c]})" for c in o[:8]))


if __name__ == "__main__":
    main()
