"""Ensemble scaling on the Sherlock-free validation set: macro top-10 of the mean log-softmax (tau 1) of k models,
averaged over random subsets of the pool, for k = 1..len(pool); and the effect of adding one extra model (e.g. the
bigger model) to the 6-model submission ensemble. Tokens aligned by val_*_widx (same kernel index numbering,
labels checked). Usage: python analysis/ens_scaling.py
"""
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402

K = "kaggle_runs/"
POOL = {
    "base_s0": K + "full2-k1/plain/val_preds_best_widx.npz", "base_s1": K + "full2-k2/plain_seed1/val_preds_best_widx.npz",
    "base_s2": K + "full3-k4/plain_seed2/val_preds_best.npz", "ph1": K + "full3-k4/ph1/val_preds_best.npz",
    "ph1_10p_s0": K + "final-a/ph1_10p/val_preds_best.npz", "ph1_10p_s1": K + "final-b/ph1_10p_seed1/val_preds_best.npz",
    "ph05": K + "full3-k4/ph05/val_preds_best.npz", "nobroad": K + "full3-k3/nobroad/val_preds_best.npz",
    "long_base": K + "full4-long/plain_long/val_preds_best.npz",
}
EXTRA = {"big_14k": "server_runs/big_lr2e4/big_d768_l12_lr2e-4/val_preds_last.npz",
         "big_30k_best": "server_runs/big_long/big_d768_l12_lr2e-4_30k/val_preds_best.npz"}
SUB6 = ("base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1")


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    allm = {**POOL, **EXTRA}
    for mode in ("sentstart", "word"):
        Z = {n: np.load(os.path.join(ROOT, p), allow_pickle=True) for n, p in allm.items()}
        common = None
        for z in Z.values():
            k = z[f"val_{mode}_corpus"] != "Sherlock"
            s = set(z[f"val_{mode}_widx"][k].tolist())
            common = s if common is None else common & s
        common = np.array(sorted(common))
        L, y = {}, None
        for n, z in Z.items():
            pos = {w: i for i, w in enumerate(z[f"val_{mode}_widx"])}
            ii = np.array([pos[w] for w in common])
            yy = z[f"val_{mode}_y"][ii]
            assert y is None or (yy == y).all(), n
            y = yy
            L[n] = lsm(z[f"val_{mode}_logits"][ii].astype(np.float64) - lp)
        acc = lambda names: bacc_at_k(np.mean([L[n] for n in names], 0), y, 10)[0]
        rng = np.random.default_rng(0)
        names = list(POOL)
        print(f"\n== val_{mode} (Sherlock-free, {len(y)} tokens), pool of {len(names)} models")
        for k in range(1, len(names) + 1):
            combos = list(itertools.combinations(names, k))
            pick = [combos[i] for i in rng.choice(len(combos), min(40, len(combos)), replace=False)]
            v = [acc(c) for c in pick]
            print(f"  k={k}: mean {np.mean(v):.3f}  (min {np.min(v):.3f}, max {np.max(v):.3f}, {len(pick)} subsets)")
        base6 = acc(SUB6)
        print(f"  submission 6-model ensemble: {base6:.3f}")
        for e in EXTRA:
            print(f"  6 + {e}: {acc(SUB6 + (e,)):.3f} ({acc(SUB6 + (e,)) - base6:+.3f}); {e} alone {acc((e,)):.3f}")
        print(f"  6 + both big: {acc(SUB6 + tuple(EXTRA)):.3f};  all {len(allm)}: {acc(tuple(allm)):.3f}")


if __name__ == "__main__":
    main()
