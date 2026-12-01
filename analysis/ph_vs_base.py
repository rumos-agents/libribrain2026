"""Phoneme models (old ph x3) vs base models (old base x3) on pooled val+test, by subgroup, with a paired cluster
bootstrap over chunks (resample whole chunks; same resample for both arms). Metric: macro top-10 within the subgroup.
Usage: python analysis/ph_vs_base.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def main():
    per = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, gi = z["v50"], z["lens"], z["gidx"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    ens = lambda ids: lsm(np.mean([lsm(per[i] - lp) for i in ids], 0))
    B, P = ens([0, 1, 2]), ens([3, 4, 5])
    ix = np.load(os.path.join(ROOT, "data/index/index.npz"))
    on, sess = ix["onset"].astype(float), ix["sess"]
    nxt = np.full(len(on), np.nan)
    same = sess[1:] == sess[:-1]
    nxt[:-1][same] = on[1:][same] - on[:-1][same]
    pos = np.concatenate([np.arange(n) for n in lens])
    L = np.repeat(lens, lens)
    task = np.repeat(z["task"], lens)
    grp = np.repeat(np.arange(len(lens)), lens)
    sc = v50 >= 0
    y = v50[sc]

    def hits(S):
        s = S[sc]
        k = np.partition(-s, 9, 1)[:, 9]
        return -s[np.arange(len(y)), y] <= k

    hb, hp = hits(B), hits(P)
    g, p_, l_, t_, gr = nxt[gi][sc], pos[sc], L[sc], task[sc], grp[sc]
    chunks = np.unique(gr)
    rows_of = {c: np.nonzero(gr == c)[0] for c in chunks}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([rows_of[c] for c in rng.choice(chunks, len(chunks))]) for _ in range(200)]

    def macro(h, idx):
        yy = y[idx]
        return float(np.mean([h[idx][yy == c].mean() for c in np.unique(yy)]))

    def row(name, mask):
        idx = np.nonzero(mask)[0]
        d = macro(hp, idx) - macro(hb, idx)
        bd = []
        for bi in boots:
            sel = bi[mask[bi]]
            if len(sel):
                bd.append(macro(hp, sel) - macro(hb, sel))
        sd = np.std(bd)
        print(f"{name:26s} n {len(idx):5d}  base {macro(hb, idx):.3f}  phoneme {macro(hp, idx):.3f}  diff {d:+.3f} "
              f"(sd {sd:.3f}, z {d / sd if sd else float('nan'):+.1f})", flush=True)

    row("ALL", np.ones(len(y), bool))
    for lo, hi in ((0, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 10)):
        row(f"gap {lo}-{hi}s", (g >= lo) & (g < hi))
    row("chunk-final (no gap)", (p_ == l_ - 1))
    row("first word", p_ == 0)
    row("middle words", (p_ > 0) & (p_ < l_ - 1))
    for c in np.unique(t_):
        row(f"corpus {c}", t_ == c)
    rec_b = np.array([hb[y == c].mean() for c in range(50)])
    rec_p = np.array([hp[y == c].mean() for c in range(50)])
    n_c = np.array([(y == c).sum() for c in range(50)])
    d = rec_p - rec_b
    o = np.argsort(d)
    print("words where phoneme is WORSE: " + ", ".join(f"{VOCAB50_NORM[c]} {d[c]:+.2f} (n {n_c[c]})" for c in o[:10]))
    print("words where phoneme is BETTER: " + ", ".join(f"{VOCAB50_NORM[c]} {d[c]:+.2f} (n {n_c[c]})" for c in o[::-1][:10]))


if __name__ == "__main__":
    main()
