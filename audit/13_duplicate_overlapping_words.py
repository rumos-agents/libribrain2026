"""Check item 5 "duplicate/overlapping words": within a unit, do any two word rows share (near-)
identical onsets, or have overlapping [onset, onset+dur) intervals? Either would let a training crop
carry two query tokens pointing at (almost) the same MEG samples with different vocab targets, or let
TrainCrops silently duplicate a word (inflating its effective weight / letting the model "cheat" by
matching two queries at the same timestamp). Pure index.npz arithmetic, no MEG needed.
"""
import os
import sys

import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)

z = np.load(os.path.join(ROOT, "data/index/index.npz"))
w = {k: z[k] for k in z.files}


def main():
    on, du, unit = w["onset"], w["dur"], w["unit"]
    order = np.lexsort((on, unit))
    on, du, unit, orig_idx = on[order], du[order], unit[order], np.arange(len(on))[order]

    same_unit = unit[1:] == unit[:-1]
    gap = on[1:] - on[:-1]                       # onset(i+1) - onset(i), consecutive within a unit
    prev_end = on[:-1] + du[:-1]

    dup_onset = same_unit & (gap < 1e-6)
    overlap = same_unit & (on[1:] < prev_end - 1e-6)
    neg_gap = same_unit & (gap < 0)

    print(f"total word rows: {len(on)}")
    print(f"consecutive-within-unit pairs with IDENTICAL onset (<1us apart): {dup_onset.sum()}")
    print(f"consecutive-within-unit pairs with onset(i+1) < onset(i) (out of time order): {neg_gap.sum()}")
    print(f"consecutive-within-unit pairs whose [onset,onset+dur) intervals OVERLAP: {overlap.sum()} "
          f"({overlap.mean():.4%} of within-unit consecutive pairs)")

    if overlap.sum():
        idx = np.nonzero(overlap)[0][:5]
        for i in idx:
            print(f"  example overlap: unit {unit[i]} onset {on[i]:.3f} dur {du[i]:.3f} (end {on[i]+du[i]:.3f}) "
                  f"-> next onset {on[i+1]:.3f} dur {du[i+1]:.3f}")
        gaps_overlap = (prev_end[overlap] - on[1:][overlap])
        print(f"  overlap magnitude: median {np.median(gaps_overlap):.4f}s, max {gaps_overlap.max():.4f}s")

    # also: exact duplicate (same sess, onset, dur, label) anywhere in the whole dataset (not just
    # consecutive-in-unit) -- would indicate an event genuinely duplicated in the source TSV.
    key = list(zip(w["sess"].tolist(), np.round(w["onset"], 4).tolist(), np.round(w["dur"], 4).tolist(), w["label"].tolist()))
    uniq, counts = np.unique(np.array(key, dtype=object), axis=0, return_counts=True) if False else (None, None)
    # np.unique on object arrays of tuples is unreliable; use a dict instead
    from collections import Counter
    c = Counter(key)
    dup_rows = sum(v - 1 for v in c.values() if v > 1)
    print(f"\nexact duplicate (sess, onset, dur, label) rows anywhere in the dataset: {dup_rows}")


if __name__ == "__main__":
    main()
