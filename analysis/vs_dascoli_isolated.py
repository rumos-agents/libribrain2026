"""Isolated-word decoding (1 s from onset, each word alone) on the SAME words: our models vs the competition reference
model (our all-data d'Ascoli reproduction, server_runs/dascoli_all/val_ses11_isolated_scores.npz), Sherlock1 ses-11
run-2 competition words. Our predictions: analysis/cache/brainonly/<model>__iso_raw.npy (rows = brain_only_eval.py's
local val words, recomputed here and matched to d'Ascoli by onset within 5 ms). Metrics: balanced top-1 / top-10
(macro over words present), ours with tau 1 prior correction, d'Ascoli on its cosine scores (it has no prior) and
with per-column centring; chunk-free bootstrap over sentence units for the paired difference.
Usage: python analysis/vs_dascoli_isolated.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import SFREQ, VOCAB50, VOCAB50_NORM  # noqa: E402
from lb.data import Index  # noqa: E402

CACHE = os.path.join(ROOT, "analysis/cache/brainonly")
ENS = {"ph14+seed21 (nominated)": ["ph1", "ph1_10p_s0", "ph1_10p_s1", "ph_base_s0", "ph_base_s1"] +
       [f"ph_fill_s{s}" for s in range(10, 19)] + ["seed21"],
       "old6 (main)": ["base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1"],
       "seed21": ["seed21"], "expert ensemble": ["expert0", "expert1", "expert3"]}


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def hits(S, y, k):
    kth = np.partition(-S, k - 1, 1)[:, k - 1]
    return -S[np.arange(len(y)), y] <= kth


def bal(h, y):
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def main():
    mmd = os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd)
          if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    w = ix.w
    va = np.nonzero((w["split"] == 1) & ((w["onset"] * SFREQ + SFREQ) < ix.n_samples[w["sess"]]) & (w["v50"] >= 0))[0]
    sid = np.array([ix.sessions[int(s)]["sid"] for s in w["sess"][va]])
    on = w["onset"][va]
    d = np.load(os.path.join(ROOT, "server_runs/dascoli_all/val_ses11_isolated_scores.npz"))
    assert list(d["vocab50"]) == list(VOCAB50) or len(d["vocab50"]) == 50
    dv = [str(x) for x in d["vocab50"]]
    perm = [dv.index(x) for x in VOCAB50]                     # d'Ascoli columns -> our VOCAB50 order
    Ds = d["scores"][:, perm].astype(np.float64)
    m_ours, m_d = [], []
    ses11 = np.nonzero(sid == "Sherlock1_ses-11_run-2")[0]
    for i in ses11:
        j = np.argmin(np.abs(d["onset_s"] - on[i]))
        if abs(d["onset_s"][j] - on[i]) < 0.005:
            m_ours.append(i)
            m_d.append(j)
    m_ours, m_d = np.array(m_ours), np.array(m_d)
    y = w["v50"][va][m_ours].astype(int)
    unit = w["unit"][va][m_ours]
    print(f"matched {len(m_ours)} of {len(ses11)} ses-11 competition words (d'Ascoli export has {int(d['in_vocab'].sum())} in-vocab)")
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[x] for x in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    rows = {}
    for name, mem in ENS.items():
        parts = [np.load(os.path.join(CACHE, f"{n}__iso_raw.npy")).astype(np.float64) for n in mem]
        rows[name] = np.mean([lsm(p - lp) for p in parts], 0)[m_ours]
    Dd = Ds[m_d]
    rows["d'Ascoli (reference) raw"] = Dd
    rows["d'Ascoli col-centred"] = Dd - Dd.mean(0, keepdims=True)
    H = {k: (hits(S, y, 1), hits(S, y, 10)) for k, S in rows.items()}
    print(f"{'model':28s} {'top-1':>7s} {'top-10':>7s}   (chance 0.020 / 0.200)")
    for k, (h1, h10) in H.items():
        print(f"{k:28s} {bal(h1, y):7.3f} {bal(h10, y):7.3f}")
    U = np.unique(unit)
    ro = {u: np.nonzero(unit == u)[0] for u in U}
    rng = np.random.default_rng(0)
    ref = "d'Ascoli col-centred"
    for k in ENS:
        d1, d10 = [], []
        for _ in range(1000):
            bi = np.concatenate([ro[u] for u in rng.choice(U, len(U))])
            d1.append(bal(H[k][0][bi], y[bi]) - bal(H[ref][0][bi], y[bi]))
            d10.append(bal(H[k][1][bi], y[bi]) - bal(H[ref][1][bi], y[bi]))
        g1, g10 = bal(H[k][0], y) - bal(H[ref][0], y), bal(H[k][1], y) - bal(H[ref][1], y)
        print(f"  {k:26s} - d'Ascoli: top-1 {g1:+.3f} (sd {np.std(d1):.3f}, z {g1 / np.std(d1):+.1f}); "
              f"top-10 {g10:+.3f} (sd {np.std(d10):.3f}, z {g10 / np.std(d10):+.1f})")


if __name__ == "__main__":
    main()
