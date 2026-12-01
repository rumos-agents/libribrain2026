"""Inspect broad data: h5 attrs, events coverage vs recording length, text identity with sub-0 ses-11/12,
and clock alignment via the word-onset evoked response (RMS over channels of the onset-locked average)."""
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import norm_word        # noqa: E402

W = os.path.join(ROOT, "data", "work")
EV = os.path.join(W, "events")


def words(path):
    ev = pd.read_csv(path, sep="\t")
    w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).sort_values("timemeg")
    w = w.assign(norm=w.segment.map(norm_word))
    return w[w.norm != ""]


def evoked(mm, onsets, pre=0.2, post=0.6, sf=250):
    a, b = int(pre * sf), int(post * sf)
    acc, n = np.zeros((mm.shape[0], a + b)), 0
    for t in onsets:
        s = int(round(t * sf))
        if s - a < 0 or s + b > mm.shape[1]:
            continue
        acc += mm[:, s - a:s + b].astype(np.float64)
        n += 1
    ev = acc / max(n, 1)
    ev -= ev[:, :a].mean(1, keepdims=True)
    rms = np.sqrt((ev ** 2).mean(0))
    return rms, n, a


def main():
    for h in sorted(glob.glob(os.path.join(W, "h5", "*.h5"))):
        with h5py.File(h) as f:
            print(os.path.basename(h)[:40], "datasets", list(f.keys()), "shape", f["data"].shape,
                  "attrs", {k: (v if np.size(v) < 5 else f"<{np.shape(v)}>") for k, v in f.attrs.items()})
    ref = {ses: words(glob.glob(os.path.join(EV, f"sub-0_ses-{ses}_task-Sherlock1_run-*_events.tsv"))[0]) for ses in ("11", "12")}
    print("\nText identity with sub-0 (word sequence) and onset differences:")
    rows = []
    for p in sorted(glob.glob(os.path.join(EV, "sub-*_task-Sherlock1_*_events.tsv"))):
        b = os.path.basename(p)
        if b.startswith("sub-0_"):
            continue
        sub, ses = int(b.split("_")[0][4:]), b.split("_")[1][4:]
        w, r = words(p), ref[ses]
        same = len(w) == len(r) and (w.norm.values == r.norm.values).all()
        d = (w.timemeg.values - r.timemeg.values) if len(w) == len(r) else np.array([np.nan])
        rows.append((sub, ses, len(w), len(r), same, float(np.nanmin(d)), float(np.nanmax(d)),
                     float(w.timemeg.min()), float(w.timemeg.max())))
    df = pd.DataFrame(rows, columns=["sub", "ses", "n_words", "n_words_sub0", "same_text", "dt_min", "dt_max", "first", "last"])
    pd.set_option("display.width", 200)
    print(df.sort_values(["sub", "ses"]).to_string(index=False))
    print(f"all same text: {df.same_text.all()}; onset - sub0 onset range {df.dt_min.min():.3f}..{df.dt_max.max():.3f} s")

    print("\nEvoked response to word onsets (RMS over channels of robust-z average; peak latency):")
    cases = [("sub-0 ses-11", "Sherlock1_ses-11_run-2", "sub-0_ses-11_task-Sherlock1_run-2_events.tsv"),
             ("sub-0 ses-10", "Sherlock1_ses-10_run-1", "sub-0_ses-10_task-Sherlock1_run-1_events.tsv"),
             ("sub-1 ses-11", "sub-1_Sherlock1_ses-11_run-1", "sub-1_ses-11_task-Sherlock1_run-1_events.tsv"),
             ("sub-13 ses-12", "sub-13_Sherlock1_ses-12_run-1", "sub-13_ses-12_task-Sherlock1_run-1_events.tsv"),
             ("sub-23 ses-11", "sub-23_Sherlock1_ses-11_run-1", "sub-23_ses-11_task-Sherlock1_run-1_events.tsv"),
             ("sub-23 ses-12", "sub-23_Sherlock1_ses-12_run-1", "sub-23_ses-12_task-Sherlock1_run-1_events.tsv")]
    for name, sid, evf in cases:
        mm = np.load(os.path.join(W, "mm", sid + ".npy"), mmap_mode="r")
        w = words(os.path.join(EV, evf))
        on = w.timemeg.values
        inside = on[on + 1.0 < mm.shape[1] / 250]
        # sentence-initial words (gap >= 0.3 s before) give a cleaner onset response
        gap = np.r_[10, np.diff(on)]
        first = on[(gap >= 0.3) & (on + 1.0 < mm.shape[1] / 250)]
        rms, n, a = evoked(mm, first)
        rms_s, _, _ = evoked(mm, first + 7.31)                  # control: shifted by an arbitrary offset
        pk = np.argmax(rms[a:a + 100]) + a
        print(f"  {name:14s} rec {mm.shape[1]/250/60:5.1f} min, words in rec {len(inside):5d}/{len(on)}, "
              f"post-pause onsets {n:4d}: peak {(pk - a) * 4:4d} ms, peak/baseline-rms {rms[pk] / rms[:a].mean():.2f} "
              f"(shifted control {rms_s[a:a + 100].max() / rms_s[:a].mean():.2f})")


if __name__ == "__main__":
    main()
