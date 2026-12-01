"""Quantify the per-session robust-scale leak: lb.data.convert_h5 computes each session's per-channel
median/MAD (used to normalise every crop cut from that session, including training crops) from the
WHOLE continuous h5 recording, with no regard for the exclusion zones that mark held-out val/test
TIMIT/MOCHATIMIT utterances. So a training crop's normalisation implicitly depends on statistics of
the file that include samples belonging to held-out text.

This measures the real effect on one downloaded session (MOCHATIMIT sub-0 ses-1, which has 52
exclusion zones) by comparing:
  (a) med/mad exactly as convert_h5 computes them (lb.data.robust_scale_params, full session)
  (b) med/mad computed the same way but with all zone samples excluded from the subsample
and reports the fraction of session time inside zones, plus the per-channel relative shift in
median and MAD. Independently re-implements the exclusion (does not alter lb/data.py).
"""
import json
import os
import sys

import h5py
import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.data import robust_scale_params, SFREQ  # noqa: E402 - read-only use of the production function

H5 = os.path.join(ROOT, "audit/dl/sub-0_ses-1_task-MOCHATIMIT_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5")


def robust_scale_params_excl(read_block, n_samples, zone_samples, stride=10, block=50000):
    """Same subsampling as lb.data.robust_scale_params, but drops any column whose absolute sample
    index falls inside a zone (zone_samples: boolean array, len n_samples, True = inside a zone)."""
    parts = []
    for s in range(0, n_samples, block):
        e = min(n_samples, s + block)
        cols = np.arange(s, e, stride)
        keep = ~zone_samples[cols]
        if keep.any():
            parts.append(read_block(s, e)[:, ::stride][:, keep])
    x = np.concatenate(parts, axis=1).astype(np.float64)
    med = np.median(x, axis=1)
    mad = np.median(np.abs(x - med[:, None]), axis=1) * 1.4826
    mad[mad <= 0] = 1.0
    return med.astype(np.float32), mad.astype(np.float32), x.shape[1]


def main():
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    si = next(i for i, s in enumerate(meta["sessions"]) if s["sid"] == "MOCHATIMIT_ses-1_run-1")
    zones = np.array(meta["zones"][str(si)])
    with h5py.File(H5, "r") as f:
        d = f["data"]
        n = d.shape[1]
        dur_s = n / SFREQ
        zone_dur = float(np.sum(zones[:, 1] - zones[:, 0]))
        print(f"session MOCHATIMIT_ses-1_run-1: duration {dur_s:.1f}s, {len(zones)} zones, "
              f"total zone time {zone_dur:.1f}s = {zone_dur/dur_s:.1%} of the session")

        zone_samples = np.zeros(n, dtype=bool)
        for a, b in zones:
            lo, hi = max(0, int(a * SFREQ)), min(n, int(np.ceil(b * SFREQ)))
            zone_samples[lo:hi] = True
        print(f"sample-level zone fraction (should match time fraction): {zone_samples.mean():.1%}")

        med_full, mad_full = robust_scale_params(lambda a, b: d[:, a:b], n)
        med_noz, mad_noz, n_used = robust_scale_params_excl(lambda a, b: d[:, a:b], n, zone_samples)
        print(f"subsample sizes: full {n // 10} cols (stride 10) vs zone-excluded {n_used} cols")

        rel_med = np.abs(med_full - med_noz) / mad_noz          # shift in units of (zone-free) MAD-sigma
        rel_mad = np.abs(mad_full / mad_noz - 1)                # relative change in scale
        print(f"\nmedian shift, in units of robust sigma: mean {rel_med.mean():.4f}, "
              f"median {np.median(rel_med):.4f}, max {rel_med.max():.4f} (channel {rel_med.argmax()})")
        print(f"MAD relative change: mean {rel_mad.mean():.4%}, median {np.median(rel_mad):.4%}, "
              f"max {rel_mad.max():.4%} (channel {rel_mad.argmax()})")

        # Translate into the actual quantity that matters: for a sample at CLIP=10 sigma (robust_scale
        # clips to +-10), how much does the normalised (x-med)/mad value shift between the two scales?
        # Use the per-channel std of med_full/mad_full (fp16 cache units) as a reference scale.
        shift_in_cache_units = np.abs(med_full - med_noz) / mad_full
        print(f"\nleaked-vs-clean normalised-value shift at a fixed raw signal level (units of the fp16 "
              f"cache's own sigma): mean {shift_in_cache_units.mean():.4f}, max {shift_in_cache_units.max():.4f}")

    print("\nContext: for Sherlock1/TheMoth sessions there are NO zones at all (val/test are whole "
          "sessions, never mixed with train in the same file), so this leak is specific to the "
          "TIMIT/MOCHATIMIT training sessions (14 + 4 = 18 of 162 sessions).")


if __name__ == "__main__":
    main()
