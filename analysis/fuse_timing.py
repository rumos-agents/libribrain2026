"""Timing-only model + isolated-window MEG evidence, on Sherlock-free val (same tokens for all).

score = log_softmax(timing) + w * (log_softmax(MEG isolated window) - log prior) - log prior   (tau = 1)
BAcc@10 for w in a grid; w chosen on a random half of the tokens and reported on the other half.
Usage: python analysis/fuse_timing.py name=val_preds.npz [...]   (val_word logits of the MEG model are used)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402

TIMING = os.path.join(ROOT, "kaggle_runs/full2-k1/plain_zero_meg/val_preds_best_widx.npz")
GRID = (0, 0.25, 0.5, 0.75, 1.0, 1.5)


def lsm(x):
    x = x.astype(float)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    T = np.load(TIMING, allow_pickle=True)
    for arg in sys.argv[1:]:
        name, p = arg.split("=", 1)
        M = np.load(p, allow_pickle=True)
        wpos = {w: i for i, w in enumerate(M["val_word_widx"])}
        for st in ("sentstart", "sentence"):
            keep = T[f"val_{st}_corpus"] != "Sherlock"
            tw = T[f"val_{st}_widx"][keep]
            idx = np.array([wpos[x] for x in tw])           # same kernel index numbering: checked by labels
            y = T[f"val_{st}_y"][keep]
            assert (M["val_word_y"][idx] == y).all()
            t, m = lsm(T[f"val_{st}_logits"][keep]), lsm(M["val_word_logits"][idx])
            half = np.random.default_rng(0).random(len(y)) < 0.5
            res = []
            for w in GRID:
                s = t + w * (m - lp) - lp
                res.append((w, bacc_at_k(s[half], y[half], 10)[0], bacc_at_k(s[~half], y[~half], 10)[0],
                            bacc_at_k(s, y, 10)[0]))
            wb = max(res, key=lambda r: r[1])
            print(f"{name:18s} {st:9s} " + " ".join(f"w{r[0]}:{r[3]:.3f}" for r in res)
                  + f" | w on half A = {wb[0]} -> half B {wb[2]:.3f} vs timing alone {res[0][2]:.3f}", flush=True)


if __name__ == "__main__":
    main()
