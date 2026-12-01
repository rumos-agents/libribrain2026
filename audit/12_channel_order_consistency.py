"""Independent check that the holdout MEG channel order matches the training channel order (item 4:
"holdout path ... channel order ... scaling consistency with training"). Neither the training h5 nor
the holdout npz is re-used from any other audit script's logic here; the method is new: MEG
magnetometers and gradiometers have systematically different raw signal amplitude (different physical
units/sensitivity), and the Elekta/MEGIN layout repeats MAG, GRAD, GRAD every 3 channels (confirmed
from the h5 'channel_types' attribute: "mag, grad, grad, mag, grad, grad, ..."). If the holdout's
channel axis were permuted relative to training (wrong order, a real and easy-to-make bug), this
mag/grad/grad period-3 amplitude fingerprint would NOT line up with the standard positions. This is a
physical-signal-based cross-check, independent of any metadata both files might share.
"""
import os
import sys

import h5py
import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.data import robust_scale_params, SFREQ  # noqa: E402

TRAIN_H5 = ROOT + "data/train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
MOCHA_H5 = ROOT + "audit/dl/sub-0_ses-1_task-MOCHATIMIT_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
HOLDOUT = ROOT + "data/holdout/subj00_holdout01_sentence.npz"


def mag_grad_fingerprint(mad, types):
    mag_mad = mad[types == "mag"]
    grad_mad = mad[types == "grad"]
    return float(np.median(mag_mad)), float(np.median(grad_mad))


def main():
    with h5py.File(TRAIN_H5, "r") as f:
        types = np.array([t.strip() for t in f.attrs["channel_types"].split(",")])
        print(f"channel_types pattern (first 9): {list(types[:9])}  (expect mag,grad,grad repeating)")
        assert list(types[:9]) == ["mag", "grad", "grad"] * 3
        med_tr, mad_tr = robust_scale_params(lambda a, b: f["data"][:, a:b], f["data"].shape[1])

    mag_tr, grad_tr = mag_grad_fingerprint(mad_tr, types)
    print(f"\nSherlock1 ses-10 (train): median MAD  mag={mag_tr:.3e}  grad={grad_tr:.3e}  "
          f"ratio grad/mag={grad_tr/mag_tr:.3f}")

    with h5py.File(MOCHA_H5, "r") as f:
        types2 = np.array([t.strip() for t in f.attrs["channel_types"].split(",")])
        assert (types2 == types).all(), "channel_types order differs between Sherlock and MOCHATIMIT h5 files!"
        med_mo, mad_mo = robust_scale_params(lambda a, b: f["data"][:, a:b], f["data"].shape[1])
    mag_mo, grad_mo = mag_grad_fingerprint(mad_mo, types)
    print(f"MOCHATIMIT ses-1 (train):    median MAD  mag={mag_mo:.3e}  grad={grad_mo:.3e}  "
          f"ratio grad/mag={grad_mo/mag_mo:.3f}  (same channel_types order confirmed across corpora)")

    s = np.load(HOLDOUT)
    meg, n_t = s["meg"], s["sentence_n_times"]
    valid = np.concatenate([meg[i, :, :n_t[i]] for i in range(len(n_t))], axis=1)
    med_ho, mad_ho = robust_scale_params(lambda a, b: valid[:, a:b], valid.shape[1], stride=1)
    mag_ho, grad_ho = mag_grad_fingerprint(mad_ho, types)
    print(f"holdout subj00 sentences:    median MAD  mag={mag_ho:.3e}  grad={grad_ho:.3e}  "
          f"ratio grad/mag={grad_ho/mag_ho:.3f}")

    # per-channel correlation of the mag/grad/grad pattern itself (not just the medians): does the
    # *channel-by-channel* MAD profile at mag positions correlate with train's, confirming alignment
    # at fine (not just aggregate) granularity?
    is_mag = types == "mag"
    corr = np.corrcoef(np.log(mad_tr[is_mag]), np.log(mad_ho[is_mag]))[0, 1]
    print(f"\nacross the 102 individual mag-channel positions: corr(log MAD train, log MAD holdout) = {corr:.3f} "
          f"(expect a clear positive correlation if channel order is aligned; near 0 if scrambled)")

    ratio_tr, ratio_ho = grad_tr / mag_tr, grad_ho / mag_ho
    consistent = 0.5 < ratio_ho / ratio_tr < 2.0
    print(f"\nVerdict: grad/mag ratio train={ratio_tr:.2f} vs holdout={ratio_ho:.2f} "
          f"(same order of magnitude: {consistent}); per-channel correlation {corr:.3f} "
          f"{'(positive, consistent with matched channel order)' if corr > 0.3 else '(WEAK/ABSENT -> investigate channel order!)'}")


if __name__ == "__main__":
    main()
