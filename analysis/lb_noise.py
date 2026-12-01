"""Leaderboard-noise simulation on Sherlock1 ses-11 (holdout-like cut windows): draw random token subsets of the
public partition's size and measure the SD of (a) a single macro top-10 score, (b) the paired difference between
two RELATED ensembles (ours vs ours + d'Ascoli, top-10 overlap ~85-90%) and (c) between two UNRELATED models
(our ensemble vs the timing-only model). Usage: python analysis/lb_noise.py [n_tokens=480] [reps=2000]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ens_variants as ev  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 480
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    c = np.load(os.path.join(ev.ROOT, "analysis/cache/ses11_mats.npz"), allow_pickle=True)
    names, mats, widx, y50, cand = list(c["names"]), c["mats"], c["widx"], c["y"], list(c["cand"])
    import json
    z = np.load(os.path.join(ev.ROOT, "data/index/index.npz"))
    meta = json.load(open(os.path.join(ev.ROOT, "data/index/index.json")))
    sid = [i for i, s in enumerate(meta["sessions"]) if s["sid"] == "Sherlock1_ses-11_run-2"][0]
    rows = np.nonzero(z["sess"] == sid)[0]
    e = np.load(os.path.join(ev.RUN, "val_ses11_sentstart_scores.npz"), allow_pickle=True)
    on = z["onset"][rows]
    j = np.clip(np.searchsorted(on, e["onset_s"]), 1, len(on) - 1)
    j = np.where(np.abs(on[j - 1] - e["onset_s"]) < np.abs(on[j] - e["onset_s"]), j - 1, j)
    ok = np.abs(on[j] - e["onset_s"]) < 0.002
    at = {g: i for i, g in enumerate(rows[j]) if ok[i]}
    keep = np.array([w in at for w in widx])
    idx = np.array([at[w] for w in widx[keep]])
    pos = {cc: i for i, cc in enumerate(cand)}
    y = np.array([pos[v] for v in y50[keep]])
    M = {k.replace(" [sentence]", ""): ev.lsm(m[keep][:, cand]) for k, m in zip(names, mats) if k.endswith("[sentence]")}
    D = e["scores"].astype(np.float64)[idx][:, cand]
    D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
    E = np.mean([M[k] for k in ev.B6], 0)
    A = E + 0.75 * D
    T = M["timing"]
    rng = np.random.default_rng(0)
    sa, d_rel, d_unrel = [], [], []
    for _ in range(reps):
        i = rng.choice(len(y), n, replace=False)
        a, b, t = ev.acc10(A[i], y[i], np.unique(y)), ev.acc10(E[i], y[i], np.unique(y)), ev.acc10(T[i], y[i], np.unique(y))
        sa.append(a)
        d_rel.append(a - b)
        d_unrel.append(b - t)
    ov = np.mean([len(set(p) & set(q)) for p, q in zip(np.argsort(-A, 1)[:, :10], np.argsort(-E, 1)[:, :10])])
    print(f"subsets of {n} of {len(y)} tokens, {reps} draws")
    print(f"single score SD                        {np.std(sa):.4f}  (95% +-{1.96 * np.std(sa):.3f})")
    print(f"paired diff, RELATED (top-10 overlap {ov:.1f}/10)  SD {np.std(d_rel):.4f}")
    print(f"paired diff, UNRELATED (ours vs timing) SD {np.std(d_unrel):.4f}")


if __name__ == "__main__":
    main()
