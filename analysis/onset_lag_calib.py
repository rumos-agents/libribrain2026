"""Known-answer calibration of the onset-lag method (analysis/onset_lag.py).

Validation sentence starts are split into two disjoint halves:
  reference = half A, cut exactly as in onset_lag.py (real 0.2 s pre-onset context);
  fake holdout = half B, cut LIKE THE HOLDOUT: epoch starts at the first word's onset, zero-padded in front (as
  onset_lag.py does for the holdout), and with onsets made LATE by a known delta (given onset = true + delta).
The method must report a lag of about -delta for each word position (and ~0 for delta = 0).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from lb.data import Index, eval_units  # noqa: E402
from onset_lag import PRE, SF, epochs, lag_search, pad_first  # noqa: E402


def main():
    mm = os.path.join(ROOT, "data/work/mm")
    sids = ["Sherlock1_ses-10_run-1", "Sherlock1_ses-11_run-2"]
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}, mm)
    ix.train_sess_allowed = None
    items = eval_units(ix, 1, "sentstart")
    m = ix.memmap(items[0][0])
    rng = np.random.default_rng(0)
    order = rng.permutation(len(items))
    A, B = [items[i] for i in order[: len(items) // 2]], [items[i] for i in order[len(items) // 2:]]
    rx, ron = [], []
    for sess, t0, t1, sl in A:                                  # reference: real pre-onset context
        a = int(round((t0 - PRE / SF) * SF))
        rx.append(np.asarray(m[:, a:int(round(t1 * SF))], dtype=np.float32))
        ron.append(ix.w["onset"][sl] - t0 + PRE / SF)
    for delta in (0.0, 0.070, 0.150, -0.070):
        fx, fon = [], []
        for sess, t0, t1, sl in B:                              # holdout-like: starts at first onset
            a = int(round(t0 * SF))
            fx.append(np.asarray(m[:, a:int(round(t1 * SF))], dtype=np.float32))
            fon.append(ix.w["onset"][sl] - t0 + delta)
        hx, hon = pad_first(fx, fon)
        line = []
        for k in range(4):
            Er, Eh = epochs(rx, ron, {k}).mean(0), epochs(hx, hon, {k}).mean(0)
            lag, r = lag_search(Er, Eh, 125)
            line.append(f"word{k}: {lag:+5.0f} ms (r {r:.2f})")
        print(f"given onsets late by {1000 * delta:+4.0f} ms (expect lag {-1000 * delta:+4.0f}): " + " | ".join(line))


if __name__ == "__main__":
    main()
