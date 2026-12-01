"""sub-29 ses-11: are its own (non-monotonic) event times right? Download its truncated h5 (~0.11 GB), convert with the
pipeline, then compare the onset-evoked statistic S (clock_check.stat) for post-pause words using
 (a) sub-29's own timemeg, (b) sub-0's timemeg + the median sub-29 - sub-0 offset (a smooth, monotonic clock)."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import session_id                              # noqa: E402
from lb.data import prepare_sessions                          # noqa: E402
from tests_broad.clock_check import SHIFTS, stat              # noqa: E402
from tests_broad.sub29_check import words_file_order, EV      # noqa: E402

W = os.path.join(ROOT, "data", "work")


def curve(x, on):
    gap = np.r_[10, np.diff(np.sort(on))]
    on_s = np.sort(on)
    sel = on_s[(gap >= 0.5) & (on_s + 2 < x.shape[1] / 250) & (on_s > 1)]
    s = np.array([stat(x, sel + d) for d in SHIFTS])
    return len(sel), s[SHIFTS == 0][0], SHIFTS[s.argmax()], s.max(), np.median(s[np.abs(SHIFTS) >= 0.5])


def main():
    sid = session_id("Sherlock1", "11", "1", "29")
    prepare_sessions([dict(sid=sid, task="Sherlock1", ses="11", run="1", subject="29")],
                     os.path.join(W, "h5"), os.path.join(W, "mm"), threads=1, keep_h5=False)
    x = np.asarray(np.load(os.path.join(W, "mm", sid + ".npy"), mmap_mode="r"), dtype=np.float32)
    own = words_file_order(os.path.join(EV, "sub-29_ses-11_task-Sherlock1_run-1_events.tsv"))
    ref = words_file_order(os.path.join(EV, "sub-0_ses-11_task-Sherlock1_run-2_events.tsv"))
    n = len(own)
    d = own.timemeg.values - ref.timemeg.values[:n]
    alt = ref.timemeg.values[:n] + np.median(d)
    inside = own.timemeg.values < x.shape[1] / 250
    print(f"sub-29 ses-11: rec {x.shape[1] / 250:.0f} s; words inside {inside.sum()}; median offset vs sub-0 {np.median(d):.2f} s")
    for name, on in (("own timemeg", own.timemeg.values), ("sub-0 timing + median offset", alt)):
        k, s0, am, smax, base = curve(x, on)
        print(f"  {name:30s}: n={k:4d} S(0)={s0:.2f} argmax {am:+.2f} s (S={smax:.2f}), median |shift|>=0.5: {base:.2f}")
    # per-sentence: does each sentence's own time or the smooth time give the stronger onset response?
    for name, on in (("own", own.timemeg.values), ("smooth", alt)):
        first = own.groupby("sentenceidx").head(1).index.values
        t = on[first]
        t = t[(t > 1) & (t + 2 < x.shape[1] / 250)]
        print(f"  sentence-initial words only ({name}): n={len(t)} S(0)={stat(x, t):.2f}")


if __name__ == "__main__":
    main()
