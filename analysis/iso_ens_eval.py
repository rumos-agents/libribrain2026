"""Expert ensemble on spliced val words: single experts, all-expert average, bootstrap vs the first expert.
Usage: python analysis/iso_ens_eval.py dir1 dir2 ...   (each dir holds expert.pt)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iso_compare import hits, macro_h  # noqa: E402
from iso_expert import ROOT, SFREQ, W, Splicer, load, lsm, run  # noqa: E402
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import Index  # noqa: E402


def main():
    dirs = sys.argv[1:]
    mmd = os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd) if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    w = ix.w
    sp = Splicer(ix, np.random.default_rng(0))
    va = np.nonzero((w["split"] == 1) & ((w["onset"] * SFREQ + W) < ix.n_samples[w["sess"]]) & (w["v50"] >= 0))[0]
    vex = [sp.example(i) for i in va]
    y, unit = w["v50"][va], w["unit"][va]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[x] for x in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    L = []
    for d in dirs:
        p = os.path.join(ROOT, d, "expert.pt")
        m, _ = load(p)
        L.append(lsm(run(m, vex) - lp))
        print(f"  {d:30s} {macro_h(hits(L[-1], y), y):.4f}", flush=True)
    h1 = hits(L[0], y)
    U0 = np.unique(unit)
    ro0 = {u: np.nonzero(unit == u)[0] for u in U0}
    for combo in ([0, 1], [0, 1, 2], list(range(len(L)))):
        if max(combo) >= len(L):
            continue
        hC = hits(np.mean([L[i] for i in combo], 0), y)
        rg = np.random.default_rng(1)
        dd = []
        for _ in range(300):
            bi = np.concatenate([ro0[u] for u in rg.choice(U0, len(U0))])
            dd.append(macro_h(hC[bi], y[bi]) - macro_h(h1[bi], y[bi]))
        print(f"  ensemble {combo}: {macro_h(hC, y):.4f} vs first expert {macro_h(hC, y) - macro_h(h1, y):+.4f} (sd {np.std(dd):.4f})", flush=True)
    E = np.mean(L, 0)
    hE = hits(E, y)
    U = np.unique(unit)
    ro = {u: np.nonzero(unit == u)[0] for u in U}
    rng = np.random.default_rng(0)
    d = []
    for _ in range(500):
        bi = np.concatenate([ro[u] for u in rng.choice(U, len(U))])
        d.append(macro_h(hE[bi], y[bi]) - macro_h(h1[bi], y[bi]))
    print(f"expert ENSEMBLE ({len(dirs)}): {macro_h(hE, y):.4f}; vs first expert {macro_h(hE, y) - macro_h(h1, y):+.4f} (sd {np.std(d):.4f})")


if __name__ == "__main__":
    main()
