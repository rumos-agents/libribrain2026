"""Ensemble weight for d'Ascoli scores under HOLDOUT-LIKE truncation, on Sherlock1 ses-11.

d'Ascoli v2 exports (kaggle_runs/dascoli-ref-v2): val_ses11_{full,sentstart,isolated}_scores.npz with onsets.
Ours: cached sentence-mode score matrices (analysis/cache/ses11_mats.npz from dascoli_compare.py SAVE_MATS),
rows = index.npz rows (widx). Tokens are aligned by onset. Metric: macro top-10 among the 47 present candidates.
Also chooses the "it's" column variant ("its" vs "it's" T5 embedding) by d'Ascoli-alone accuracy.
2-fold x 20 cross-validated gain of ours + w * zrow(d'Ascoli) over ours alone.
Usage: python analysis/fit_dascoli_trunc.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, os.environ.get("DASCOLI_RUN", "kaggle_runs/dascoli-ref-v2"))
GRID = (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
ITS = 34                                                              # column of "it’s" in VOCAB50 order


def acc10(s, y, cls):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in cls if (y == c).any()]))


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def zrow(d):
    return (d - d.mean(1, keepdims=True)) / d.std(1, keepdims=True)


def main():
    c = np.load(os.path.join(ROOT, "analysis/cache/ses11_mats.npz"), allow_pickle=True)
    names, mats, widx, y50, cand = list(c["names"]), c["mats"], c["widx"], c["y"], list(c["cand"])
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    sid = [i for i, s in enumerate(meta["sessions"]) if s["sid"] == "Sherlock1_ses-11_run-2"][0]
    rows = np.nonzero(z["sess"] == sid)[0]
    pos = {cc: i for i, cc in enumerate(cand)}
    y = np.array([pos[v] for v in y50])
    cls = np.unique(y)
    ours = {n.replace(" [sentence]", ""): lsm(m[:, cand]) for n, m in zip(names, mats) if n.endswith("[sentence]")}
    for mode in ("full", "sentstart", "isolated"):
        e = np.load(os.path.join(V2, f"val_ses11_{mode}_scores.npz"), allow_pickle=True)
        on = z["onset"][rows]
        j = np.searchsorted(on, e["onset_s"])                         # rows sorted by onset within the session
        j = np.clip(j, 1, len(on) - 1)
        j = np.where(np.abs(on[j - 1] - e["onset_s"]) < np.abs(on[j] - e["onset_s"]), j - 1, j)
        ok = np.abs(on[j] - e["onset_s"]) < 0.002
        g = rows[j]
        at = {gg: i for i, gg in enumerate(g) if ok[i]}
        miss = np.array([w not in at for w in widx])
        assert miss.mean() < 0.01, f"{mode}: {miss.mean():.3f} of cached tokens not found in the export"
        idx = np.array([at.get(w, 0) for w in widx])
        best = None
        for variant in ("its", "it's"):
            S = e["scores"].astype(np.float64).copy()
            if variant == "it's":
                S[:, ITS] = e["scores_its_contraction"]
            D = zrow(S[idx][:, cand])
            a = acc10(D[~miss], y[~miss], cls)
            print(f"{mode:9s} d'Ascoli alone ({variant} column): {a:.3f}   mean avail {e['avail_s'][idx].mean():.2f} s")
            if best is None or a > best[0]:
                best = (a, variant, D)
        D = best[2]
        if mode == "isolated":
            continue
        rng = np.random.default_rng(0)
        splits = [rng.random(len(y)) < 0.5 for _ in range(20)]
        for combo in (("timing",), ("base_s0", "base_s1", "base_s2"), ("ph1", "ph1_10p_s0", "ph1_10p_s1"),
                      ("base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1")):
            E = np.mean([ours[k] for k in combo], 0)
            alone = acc10(E, y, cls)
            gains = []
            for h in splits:
                for A, B in ((h, ~h), (~h, h)):
                    w = max(GRID, key=lambda w: acc10(E[A] + w * D[A], y[A], cls))
                    gains.append(acc10(E[B] + w * D[B], y[B], cls) - acc10(E[B], y[B], cls))
            wf = max(GRID, key=lambda w: acc10(E + w * D, y, cls))
            print(f"   {mode:9s} {'+'.join(combo):52s} alone {alone:.3f}  +d'Ascoli cv {alone + np.mean(gains):.3f} "
                  f"(gain {np.mean(gains):+.3f})  w {wf}  [{best[1]} column]", flush=True)


if __name__ == "__main__":
    main()
