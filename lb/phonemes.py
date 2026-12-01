"""Phoneme annotations for an auxiliary frame-level loss.

Every event TSV has kind=='phoneme' rows (segment like 'b_B' / 'uh_I' / 'k_E', timemeg, duration). We keep
the base phoneme (before '_'), build a table aligned with the index's session order, and produce per-sample
frame labels for a crop: 0 = no phoneme (silence / gap), 1..P = phoneme id, at 250 Hz.
"""
import json
import os
import re

import numpy as np
import pandas as pd

from .common import events_relpath


def build(events_dir, index_dir):
    """Write index_dir/phonemes.npz (sess, onset, dur, pid sorted by sess then onset) + phonemes.json."""
    meta = json.load(open(os.path.join(index_dir, "index.json")))
    rows = []
    for si, s in enumerate(meta["sessions"]):
        subj = s.get("subject", "0")
        p = os.path.join(events_dir, os.path.basename(events_relpath(s["task"], s["ses"], s["run"], subj)))
        if not os.path.exists(p):
            continue
        ev = pd.read_csv(p, sep="\t", usecols=lambda c: c in ("kind", "segment", "timemeg", "duration"))
        ph = ev[ev.kind == "phoneme"].dropna(subset=["segment", "timemeg", "duration"])
        base = ph.segment.astype(str).map(lambda x: re.sub(r"_.*$", "", x).lower())
        for t, d, b in zip(ph.timemeg.values, ph.duration.values, base.values):
            rows.append((si, float(t), float(d), b))
    df = pd.DataFrame(rows, columns=["sess", "onset", "dur", "ph"]).sort_values(["sess", "onset"])
    names = sorted(df.ph.unique())
    pid = {n: i + 1 for i, n in enumerate(names)}            # 0 reserved for "no phoneme"
    np.savez(os.path.join(index_dir, "phonemes.npz"), sess=df.sess.values.astype(np.int16), onset=df.onset.values,
             dur=df.dur.values.astype(np.float32), pid=df.ph.map(pid).values.astype(np.int16))
    json.dump(dict(phonemes=names), open(os.path.join(index_dir, "phonemes.json"), "w"))
    return len(df), names


class PhonemeTable:
    def __init__(self, index_dir, sfreq=250.0):
        z = np.load(os.path.join(index_dir, "phonemes.npz"))
        self.sess, self.onset, self.dur, self.pid = z["sess"], z["onset"], z["dur"], z["pid"]
        self.names = json.load(open(os.path.join(index_dir, "phonemes.json")))["phonemes"]
        self.n_classes = len(self.names) + 1
        self.sfreq = sfreq
        n = int(self.sess.max()) + 1 if len(self.sess) else 0
        self.start = np.searchsorted(self.sess, np.arange(n + 1))   # rows of session s: start[s]:start[s+1]

    def frames(self, sess, a, b):
        """int16 labels for samples [a, b) of session `sess` (0 = none)."""
        out = np.zeros(b - a, dtype=np.int16)
        if sess + 1 >= len(self.start):
            return out
        lo, hi = self.start[sess], self.start[sess + 1]
        on = self.onset[lo:hi]
        t0, t1 = a / self.sfreq, b / self.sfreq
        i0 = max(lo, lo + np.searchsorted(on, t0 - 2.0))
        i1 = lo + np.searchsorted(on, t1)
        for i in range(i0, i1):
            s0 = int(round(self.onset[i] * self.sfreq)) - a
            s1 = int(round((self.onset[i] + self.dur[i]) * self.sfreq)) - a
            if s1 > 0 and s0 < b - a:
                out[max(0, s0):min(b - a, s1)] = self.pid[i]
        return out
