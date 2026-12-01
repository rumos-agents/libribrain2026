"""Check item 4: scaling consistency between the holdout path and the training path.

Training (lb.data.convert_h5): each session gets ONE per-channel robust median/MAD computed from
that session's OWN full continuous recording, applied to every crop cut from it.

Holdout (lb.data.load_holdout): for the sentence source, ONE per-channel median/MAD is computed by
POOLING the valid samples of ALL 156 short sentence clips for the subject together (not per-clip, not
per-session); for the word source, a SEPARATE pooled scale is computed from all 92 isolated 1 s
epochs. This is a different pooling regime from training (many short, discontinuous clips vs one long
continuous recording), and PLAN.md's own stated preference is "normalise per window or per recording,
never with whole-session std". This script quantifies how much it would matter if scaling were done
per individual clip instead of pooled, and sanity-checks the holdout's robust sigma is the same order
of magnitude as a real training session's (not inflated/deflated by a bad pooling choice).

Uses only local data (data/holdout/*.npz, data/train/*.h5) -- no downloads.
"""
import os
import sys

import h5py
import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.data import robust_scale_params, SFREQ  # noqa: E402

HOLDOUT = os.path.join(ROOT, "data/holdout/subj00_holdout01_sentence.npz")
TRAIN_H5 = ROOT + "data/train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"


def main():
    s = np.load(HOLDOUT)
    meg, n_t = s["meg"], s["sentence_n_times"]
    n_sent = len(n_t)
    print(f"{n_sent} sentence clips, durations {n_t.min()/SFREQ:.2f}-{n_t.max()/SFREQ:.2f}s "
          f"(median {np.median(n_t)/SFREQ:.2f}s)")

    # (a) pooled scale, exactly as lb.data.load_holdout computes it
    valid = np.concatenate([meg[i, :, :n_t[i]] for i in range(n_sent)], axis=1)
    med_pool, mad_pool = robust_scale_params(lambda a, b: valid[:, a:b], valid.shape[1], stride=1)
    print(f"pooled-across-clips (what load_holdout actually uses): median MAD across channels "
          f"{np.median(mad_pool):.3e}, range [{mad_pool.min():.3e}, {mad_pool.max():.3e}] (raw MEG units)")

    # (b) per-clip scale for every sentence individually
    per_clip_med = np.zeros((n_sent, 306), dtype=np.float32)
    per_clip_mad = np.zeros((n_sent, 306), dtype=np.float32)
    for i in range(n_sent):
        x = meg[i, :, :n_t[i]]
        if n_t[i] < 20:
            per_clip_med[i], per_clip_mad[i] = med_pool, mad_pool  # too short to estimate; skip
            continue
        m = np.median(x, axis=1)
        mad = np.median(np.abs(x - m[:, None]), axis=1) * 1.4826
        mad[mad <= 0] = 1.0
        per_clip_med[i], per_clip_mad[i] = m, mad

    # how far would the normalised value of a fixed raw signal shift, per clip, if its own scale had
    # been used instead of the pooled one actually applied?
    dmed = np.abs(per_clip_med - med_pool[None]) / mad_pool[None]
    dmad = np.abs(per_clip_mad / mad_pool[None] - 1)
    print(f"\nper-clip vs pooled scale (if each clip had been normalised with its OWN stats instead):")
    print(f"  median shift (units of pooled MAD): mean {dmed.mean():.3f}, p95 {np.percentile(dmed,95):.3f}, "
          f"max {dmed.max():.3f}")
    print(f"  MAD relative difference: mean {dmad.mean():.1%}, p95 {np.percentile(dmad,95):.1%}, "
          f"max {dmad.max():.1%}")
    worst = np.unravel_index(np.argmax(dmed), dmed.shape)
    print(f"  worst case: sentence {worst[0]} (dur {n_t[worst[0]]/SFREQ:.2f}s), channel {worst[1]}")

    # (c) sanity: is the holdout's pooled sigma the same order of magnitude as a real training
    # session's per-session sigma (both computed the same way, on raw/unscaled signal)?
    with h5py.File(TRAIN_H5, "r") as f:
        d = f["data"]
        med_train, mad_train = robust_scale_params(lambda a, b: d[:, a:b], d.shape[1])
    ratio = mad_pool / mad_train
    print(f"\ntrain session (Sherlock1 ses-10) median MAD across channels: {np.median(mad_train):.3e} (raw MEG units)")
    print(f"holdout pooled vs train-session MAD ratio per channel: median {np.median(ratio):.3f}, "
          f"range [{ratio.min():.3f}, {ratio.max():.3f}]  "
          f"(PLAN.md: whole-session std inflates ~2.5x from drift -- a ratio far from 1 here would be "
          f"consistent with that kind of mismatch; note holdout clips and this Sherlock session are "
          f"different corpora/recording stretches so some difference is expected regardless)")


if __name__ == "__main__":
    main()
