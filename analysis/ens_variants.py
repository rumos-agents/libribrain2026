"""Proposed ensemble variants on Sherlock1 ses-11 with holdout-like CUT windows (d'Ascoli 'sentstart' export),
fixed weights (no re-tuning), paired bootstrap of each variant against the submitted one (A).

Ours: mean log-softmax over the 47 candidates of the chosen models' sentence-mode, tau-1 scores (cache from
dascoli_compare.py). D: row-z-scored d'Ascoli cosine scores. Metric: macro top-10 among the 47 candidates.
Usage: DASCOLI_RUN=server_runs/dascoli_all python analysis/ens_variants.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, os.environ.get("DASCOLI_RUN", "server_runs/dascoli_all"))
B6 = ("base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1")


def acc10(s, y, cls):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in cls if (y == c).any()]))


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    c = np.load(os.path.join(ROOT, "analysis/cache/ses11_mats.npz"), allow_pickle=True)
    names, mats, widx, y50, cand = list(c["names"]), c["mats"], c["widx"], c["y"], list(c["cand"])
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    sid = [i for i, s in enumerate(meta["sessions"]) if s["sid"] == "Sherlock1_ses-11_run-2"][0]
    rows = np.nonzero(z["sess"] == sid)[0]
    e = np.load(os.path.join(RUN, "val_ses11_sentstart_scores.npz"), allow_pickle=True)
    on = z["onset"][rows]
    j = np.clip(np.searchsorted(on, e["onset_s"]), 1, len(on) - 1)
    j = np.where(np.abs(on[j - 1] - e["onset_s"]) < np.abs(on[j] - e["onset_s"]), j - 1, j)
    ok = np.abs(on[j] - e["onset_s"]) < 0.002
    at = {g: i for i, g in enumerate(rows[j]) if ok[i]}
    keep = np.array([w in at for w in widx])
    idx = np.array([at[w] for w in widx[keep]])
    pos = {cc: i for i, cc in enumerate(cand)}
    y = np.array([pos[v] for v in y50[keep]])
    cls = np.unique(y)
    M = {n.replace(" [sentence]", ""): lsm(m[keep][:, cand]) for n, m in zip(names, mats) if n.endswith("[sentence]")}
    D = e["scores"].astype(np.float64)[idx][:, cand]
    D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
    av = e["avail_s"][idx][:, None]
    E6 = np.mean([M[k] for k in B6], 0)
    E7 = np.mean([M[k] for k in ("timing",) + B6], 0)
    V = {
        "ours alone (base3+ph3)": E6,
        "A  submitted: + 0.75 D": E6 + 0.75 * D,
        "1  + 1.5 D": E6 + 1.5 * D,
        "2  + 0.75 D only where avail >= 1.5 s": E6 + 0.75 * D * (av >= 1.5),
        "3  timing+base3+ph3 + 0.75 D": E7 + 0.75 * D,
        "3b timing+base3+ph3 alone": E7,
    }
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(500)]
    ref = V["A  submitted: + 0.75 D"]
    print(f"run {os.path.relpath(RUN, ROOT)}; n tokens {len(y)}; d'Ascoli alone {acc10(D, y, cls):.3f}")
    print(f"{'variant':42s} {'acc10':>6s} {'vs A':>7s} {'sd':>6s}")
    for k, s in V.items():
        d = [acc10(s[i], y[i], cls) - acc10(ref[i], y[i], cls) for i in boots]
        print(f"{k:42s} {acc10(s, y, cls):6.3f} {acc10(s, y, cls) - acc10(ref, y, cls):+7.3f} {np.std(d):6.3f}", flush=True)


if __name__ == "__main__":
    main()
