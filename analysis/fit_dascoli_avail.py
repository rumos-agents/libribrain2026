"""Does d'Ascoli help holdout-like SENTENCE words when weighted by how much MEG follows the word?

Sherlock1 ses-11, d'Ascoli 'sentstart' export (chunks <= 9 words, MEG ends 1 s after the chunk's last word;
avail_s per token). Tokens are binned by avail_s; within each bin the fusion weight w is chosen on one half and the
gain over ours alone is measured on the other (2-fold x 20 splits). Ours = mean log-softmax of the chosen models'
sentence-mode scores (cache from dascoli_compare.py). Metric: macro top-10 among the 47 candidates, computed over
the tokens of the bin. Also the holdout's share of sentence rows per bin.
Usage: DASCOLI_RUN=kaggle_runs/dascoli-ref-v2 python analysis/fit_dascoli_avail.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, os.environ.get("DASCOLI_RUN", "kaggle_runs/dascoli-ref-v2"))
GRID = (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
BINS = ((1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.01))
COMBO = ("base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1")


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
    E = np.mean([lsm(m[keep][:, cand]) for n, m in zip(names, mats) if n.replace(" [sentence]", "") in COMBO
                 and n.endswith("[sentence]")], 0)
    D = e["scores"].astype(np.float64)[idx][:, cand]
    D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
    av = e["avail_s"][idx]
    h = np.load(os.path.join(ROOT, "kaggle_runs/dascoli-ref-v2/holdout_dascoli_scores.npz"))
    hav = h["avail_s"][:868]
    rng = np.random.default_rng(0)
    print(f"run {os.path.relpath(RUN, ROOT)}; ours = {'+'.join(COMBO)}; n tokens {len(y)}")
    print(f"{'avail s':>11s} {'n':>5s} {'holdout share':>13s} {'ours':>6s} {'+dAsc cv':>8s} {'gain':>7s} {'w(full)':>7s}")
    for lo, hi in BINS:
        b = (av >= lo) & (av < hi)
        Eb, Db, yb = E[b], D[b], y[b]
        alone = acc10(Eb, yb, cls)
        gains = []
        for _ in range(20):
            s = rng.random(b.sum()) < 0.5
            for A, B in ((s, ~s), (~s, s)):
                w = max(GRID, key=lambda w: acc10(Eb[A] + w * Db[A], yb[A], cls))
                gains.append(acc10(Eb[B] + w * Db[B], yb[B], cls) - acc10(Eb[B], yb[B], cls))
        wf = max(GRID, key=lambda w: acc10(Eb + w * Db, yb, cls))
        print(f"{lo:4.1f}-{hi:4.1f} {b.sum():5d} {np.mean((hav >= lo) & (hav < hi)):13.2f} {alone:6.3f} "
              f"{alone + np.mean(gains):8.3f} {np.mean(gains):+7.3f} {wf:7.2f}", flush=True)


if __name__ == "__main__":
    main()
