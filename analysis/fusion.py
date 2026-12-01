"""Late fusion of a MEG-only decoder and a timing model, per word, on the val 'sentstart' words.

  score(w) = wm * [log p_meg(w|window) - log prior(w)] + [log p_tim(w|rhythm) - log prior(w)] + (1 - tau) * log prior(w)
  (each model's log-likelihood ratio counted once; the prior added back once, scaled by 1 - tau)

p_meg: val_word logits of a MEG model (isolated 1 s windows; every val vocab word), aligned by word index.
p_tim: val_sentstart logits of a timing model (e.g. the zero-MEG network) - or of any sentence model.
Grid over lam, tau on val (2 parameters; report the grid, and confirm the chosen point on test later).
Usage: python analysis/fusion.py <meg_val_preds.npz> <timing_val_preds.npz>
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402


def lsm(x):
    x = x.astype(np.float64)
    return x - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)) - x.max(1, keepdims=True)


def main():
    meg, tim = np.load(sys.argv[1]), np.load(sys.argv[2])
    wm, lm = meg["val_word_widx"], lsm(meg["val_word_logits"])
    wt, lt, yt = tim["val_sentstart_widx"], lsm(tim["val_sentstart_logits"]), tim["val_sentstart_y"].astype(int)
    pos = {w: i for i, w in enumerate(wm)}
    keep = np.array([w in pos for w in wt])
    idx = np.array([pos[w] for w in wt[keep]])
    lm, lt, y = lm[idx], lt[keep], yt[keep]
    assert (meg["val_word_y"][idx].astype(int) == y).all(), "label mismatch after alignment"
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], dtype=float) + 1
    lp = np.log(f / f.sum())
    print(f"aligned words: {len(y)} ({len(np.unique(y))} classes)")
    for name, sc in (("MEG only", lm), ("timing only", lt)):
        print(f"  {name:12s} " + "  ".join(f"tau{t}: {bacc_at_k(sc - t * lp, y, 10)[0]:.3f}" for t in (0.0, 0.5, 1.0)))
    print("  fused: rows wm (MEG weight), cols tau 0 / 0.5 / 1")
    for wm_ in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        print(f"   wm {wm_:4.2f}: " + "  ".join(
            f"{bacc_at_k(wm_ * (lm - lp) + (lt - lp) + (1 - t) * lp, y, 10)[0]:.3f}" for t in (0.0, 0.5, 1.0)))


if __name__ == "__main__":
    main()
