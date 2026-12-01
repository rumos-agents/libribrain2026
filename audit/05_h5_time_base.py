"""Check: do event TSV 'timemeg' values share the same clock/origin as the h5 sample grid that
lb.data.make_example implicitly assumes (sample index a == round(t * SFREQ), i.e. h5 column 0 is
t=0s)? lb/data.py never reads the h5's own 'times' dataset -- it just treats sample index / SFREQ as
time. If a session's 'times' array did not start at 0 (e.g. a pre-trigger baseline kept in the file),
every onset -> sample conversion in TrainCrops/EvalSet/make_example would be silently offset.

Checked on the two h5 files available locally without further download (one Sherlock1 train session,
one MOCHATIMIT session fetched for the scale-leak check), across two corpora with different acquisition
setups. This is necessarily a sample of 2 of 162 sessions, not an exhaustive check.
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.common import norm_word  # noqa: E402
from lb.data import SFREQ  # noqa: E402

CASES = [
    ("Sherlock1_ses-10", ROOT + "data/train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5",
     ROOT + "data/events/sub-0_ses-10_task-Sherlock1_run-1_events.tsv"),
    ("MOCHATIMIT_ses-1", ROOT + "audit/dl/sub-0_ses-1_task-MOCHATIMIT_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5",
     ROOT + "data/events/sub-0_ses-1_task-MOCHATIMIT_run-1_events.tsv"),
]


def main():
    for name, h5_path, ev_path in CASES:
        print(f"=== {name} ===")
        with h5py.File(h5_path, "r") as f:
            assert "times" in f, "no explicit 'times' dataset -- cannot cross-check origin this way"
            t = f["times"][:]
            n = f["data"].shape[1]
            d_attr = float(f.attrs.get("duration_seconds", -1))
            print(f"  h5['times']: first={t[0]:.6f}s last={t[-1]:.6f}s n={len(t)} "
                  f"(expected last = (n-1)/SFREQ = {(n-1)/SFREQ:.6f}s)")
            step = np.diff(t)
            print(f"  step size: mean={step.mean():.6f}s std={step.std():.2e}s (1/SFREQ={1/SFREQ:.6f}s)")
            same_as_index = np.allclose(t, np.arange(n) / SFREQ, atol=1e-4)
            print(f"  h5['times'] == arange(n)/SFREQ (what lb.data assumes): {same_as_index}")
            print(f"  attrs duration_seconds={d_attr:.3f}s vs n/SFREQ={n/SFREQ:.3f}s")
            assert t[0] == 0.0, "h5 time axis does not start at 0 -- onset/SFREQ sample mapping would be WRONG"
            assert same_as_index

        ev = pd.read_csv(ev_path, sep="\t")
        w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"])
        tmin, tmax = w.timemeg.min(), w.timemeg.max()
        print(f"  events timemeg range: [{tmin:.3f}, {tmax:.3f}]s; h5 duration {n/SFREQ:.3f}s "
              f"(timemeg max should be well inside, not near/above the session duration, and not "
              f"suspiciously offset from 0 at the start)")
        assert 0 <= tmin < 120, f"first word onset implausibly late ({tmin:.1f}s) -- possible clock offset"
        assert tmax < n / SFREQ, "a word onset falls AFTER the end of the recording -- clock mismatch or bad data"
        print()
    print("All checked sessions: h5 time axis starts at 0 and matches sample_index/SFREQ exactly; "
          "event timemeg values fall inside the recording and are not offset. No clock mismatch found "
          "in the 2 sessions sampled (Sherlock + MOCHATIMIT families).")


if __name__ == "__main__":
    main()
