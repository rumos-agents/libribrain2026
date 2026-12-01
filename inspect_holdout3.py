"""Per-window scale comparison (train word windows vs holdout windows), and last-word duration leak.

Memory-light: training windows are read lazily from the h5 (no full-recording load), capped at
N_TRAIN_WIN windows; per-channel MAD uses a strided subsample of the recording.
"""
import numpy as np
import pandas as pd
import h5py

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/data/"
SF = 250.0
N_TRAIN_WIN = 600


def win_std(X, types):
    X = X - X.mean(-1, keepdims=True)  # per-window, per-channel demean
    sd = X.std(-1)
    return {typ: float(np.median(sd[:, types == typ])) for typ in ("mag", "grad")}


def main():
    s = np.load(ROOT + "holdout/subj00_holdout01_sentence.npz")
    w = np.load(ROOT + "holdout/subj00_holdout2_word.npz")
    ev = pd.read_csv(ROOT + "train/sub-0_ses-10_task-Sherlock1_run-1_events.tsv", sep="\t")
    ev = ev[ev.kind == "word"].dropna(subset=["timemeg"])
    rng = np.random.default_rng(0)
    with h5py.File(ROOT + "train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5") as f:
        d = f["data"]
        types = np.array([t.strip() for t in f.attrs["channel_types"].split(",")])
        idx = (ev.timemeg.values * SF).round().astype(int)
        idx = idx[(idx >= 0) & (idx + 250 <= d.shape[1])]
        idx = np.sort(rng.choice(idx, min(N_TRAIN_WIN, len(idx)), replace=False))
        Xtr = np.stack([d[:, i:i + 250] for i in idx])
        # strided subsample of the recording (every 20th sample) for robust per-channel scale
        sub = d[:, ::20]
    meg_s, n_t = s["meg"], s["sentence_n_times"]
    on, m = s["word_onsets_s"], s["word_mask"]
    Xh = np.stack([meg_s[i, :, int(round(o * SF)):int(round(o * SF)) + 250]
                   for i in range(len(m)) for o in on[i, m[i]]])
    for name, X in [("train word windows", Xtr), ("holdout sentence windows", Xh), ("holdout isolated words", w["meg"])]:
        st = win_std(X, types)
        print(f"  {name:26s} n={len(X):5d}  median within-window std: mag={st['mag']:.3g} grad={st['grad']:.3g}")
    del Xtr, Xh

    hs = np.concatenate([meg_s[i, :, :n_t[i]:20] for i in range(len(n_t))], axis=1)
    for name, X in [("train recording (1/20 subsample)", sub), ("holdout sentences (1/20 subsample)", hs)]:
        mad = np.median(np.abs(X - np.median(X, 1, keepdims=True)), 1)
        print(f"  {name:34s} median per-channel MAD: mag={np.median(mad[types=='mag']):.3g} grad={np.median(mad[types=='grad']):.3g}")

    last = np.array([on[i, m[i]].max() for i in range(len(n_t))])
    tail = n_t / SF - float(s["sentence_extra_end_s"]) - last
    print(f"\n  implied last-word duration (end - 1.0s - last onset): min={tail.min():.3f} median={np.median(tail):.3f} max={tail.max():.3f}")
    print(f"  train word durations: p5={ev.duration.quantile(.05):.3f} median={ev.duration.median():.3f} p95={ev.duration.quantile(.95):.3f}")


if __name__ == "__main__":
    main()
