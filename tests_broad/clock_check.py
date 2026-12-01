"""Clock check: h5 'times' start/end, and the onset-shift curve of the word-onset evoked response.
For each session, evoked statistic S(shift) = mean RMS over channels in [0.05, 0.5] s after (onset+shift)
divided by the RMS in [-0.2, 0] s; post-pause words only. Correct alignment -> S maximal near shift 0."""
import glob
import os
import sys

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests_broad.inspect_broad import words      # noqa: E402

W = os.path.join(ROOT, "data", "work")
SHIFTS = np.round(np.arange(-1.0, 1.0001, 0.05), 3)


def stat(mm, on, sf=250):
    a, b = 50, 125
    acc, n = np.zeros((mm.shape[0], a + b)), 0
    for t in on:
        s = int(round(t * sf))
        if s - a < 0 or s + b > mm.shape[1]:
            continue
        acc += mm[:, s - a:s + b]
        n += 1
    ev = acc / n
    ev -= ev[:, :a].mean(1, keepdims=True)
    rms = np.sqrt((ev ** 2).mean(0))
    return rms[a + 12:].mean() / rms[:a].mean()


def main():
    for h in sorted(glob.glob(os.path.join(W, "h5", "*.h5"))):
        with h5py.File(h) as f:
            t = f["times"]
            print(f"{os.path.basename(h)[:14]:14s} times[0] {t[0]:.4f} times[-1] {t[-1]:.3f} n {t.shape[0]} "
                  f"dt {t[1] - t[0]:.4f}")
    cases = [("Sherlock1_ses-11_run-2", "sub-0_ses-11_task-Sherlock1_run-2"), ("Sherlock1_ses-10_run-1", "sub-0_ses-10_task-Sherlock1_run-1")]
    cases += [(f"sub-{s}_Sherlock1_ses-{e}_run-1", f"sub-{s}_ses-{e}_task-Sherlock1_run-1") for s, e in (("1", "11"), ("13", "12"), ("23", "11"), ("23", "12"))]
    for sid, ev in cases:
        mm = np.load(os.path.join(W, "mm", sid + ".npy"), mmap_mode="r")
        x = np.asarray(mm, dtype=np.float32)          # <= 212 MB fp16 -> 420 MB float32
        on = words(os.path.join(W, "events", ev + "_events.tsv")).timemeg.values
        gap = np.r_[10, np.diff(on)]
        sel = on[(gap >= 0.5) & (on + 2 < x.shape[1] / 250)]
        s = np.array([stat(x, sel + d) for d in SHIFTS])
        print(f"{sid:32s} n={len(sel):4d}  S(0)={s[SHIFTS == 0][0]:.2f}  argmax shift {SHIFTS[s.argmax()]:+.2f} s "
              f"(S={s.max():.2f}); median S over |shift|>=0.5: {np.median(s[np.abs(SHIFTS) >= 0.5]):.2f}")
        del x


if __name__ == "__main__":
    main()
