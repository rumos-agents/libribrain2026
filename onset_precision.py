"""How precise are word onsets? Check quantisation (forced-aligner frame grid) and implausibly short gaps,
in training events and in the holdout sentence onsets. Tiny memory footprint."""
import glob
import os
import numpy as np
import pandas as pd

D = "/home/rumo/Work/python/competitions/libribrain2026/data/"


def on_grid(x, step):
    r = np.abs(x / step - np.round(x / step))
    return float((r < 1e-3).mean())


def main():
    s = np.load(D + "holdout/subj00_holdout01_sentence.npz")
    on, m = s["word_onsets_s"].astype(np.float64), s["word_mask"]
    rel = np.concatenate([on[i, m[i]] - on[i, m[i]].min() for i in range(len(m))])
    rel = rel[rel > 0]
    print(f"holdout relative onsets on 10 ms grid: {on_grid(rel, 0.01):.3f}, on 4 ms grid: {on_grid(rel, 0.004):.3f}, n={len(rel)}")
    g = np.concatenate([np.diff(on[i, m[i]]) for i in range(len(m)) if m[i].sum() > 1])
    print(f"holdout gaps: <=10ms {np.sum(g <= 0.0105)}, <=30ms {np.sum(g <= 0.0305)}, <=50ms {np.sum(g <= 0.0505)} of {len(g)}")

    for path in sorted(glob.glob(D + "events/*.tsv")):
        ev = pd.read_csv(path, sep="\t")
        w = ev[ev.kind == "word"].dropna(subset=["timemeg"]).sort_values("timemeg")
        ph = ev[ev.kind == "phoneme"].dropna(subset=["timemeg"])
        name = os.path.basename(path).split("task-")[1].split("_")[0]
        dur = w.duration.dropna().values
        rel_s = w.timesentence.dropna().values if "timesentence" in w else np.array([])
        gaps = np.diff(w.timemeg.values)
        print(f"{name:11s} word dur on 10ms grid: {on_grid(dur, 0.01):.3f} | timesentence on 10ms grid: {on_grid(rel_s, 0.01):.3f} | "
              f"min word dur {dur.min():.3f}s, words with dur<=30ms {np.mean(dur <= 0.0305):.3f} | "
              f"onset gaps<=30ms {np.mean(gaps <= 0.0305):.3f} | min phoneme dur {ph.duration.min():.3f}s")


if __name__ == "__main__":
    main()
