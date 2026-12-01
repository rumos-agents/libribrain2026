"""Empirically test TrainCrops (lb.data) against the real zone list from data/index/index.json:
do any sampled training crops overlap a held-out TIMIT/MOCHATIMIT val/test utterance's exclusion
zone [first_onset-0.5, last_offset+1.0]?

Uses the REAL Index and REAL TrainCrops classes from lb.data (not reimplemented), against the
REAL index.npz/index.json. To avoid downloading all 162 session h5/memmaps (not needed to test the
*geometry* of sampling), Index.memmap is monkeypatched to return cheap zero arrays tagged with their
session id, and n_samples is set generously from the index itself so no word is excluded by a
missing recording. The overlap check itself is independent of lb.data.Index.in_zone: it is
recomputed here from the raw zones dict loaded straight from index.json.

Includes a positive control (ablation): with Index.in_zone forced to always return False, the same
sampler is run and checked the same way, to prove the overlap test would actually catch overlaps if
the real guard were broken (an all-negative result is only informative once a positive control fires).
"""
import json
import os
import sys

import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
import lb.data as lbd  # noqa: E402
from lb.data import Index, TrainCrops, SFREQ, MAX_T  # noqa: E402

IDX_DIR = os.path.join(ROOT, "data/index")


class FakeMM:
    """Stands in for np.load(..., mmap_mode='r'): supports mm[:, a:b] -> zeros, tagged with sess id."""

    def __init__(self, sess, n):
        self.sess, self.n = sess, n
        self.shape = (306, n)

    def __getitem__(self, key):
        _, sl = key
        a, b = sl.start or 0, min(sl.stop, self.n)
        return np.zeros((306, max(0, b - a)), dtype=np.float32)


def build_index_with_fake_data():
    z = np.load(os.path.join(IDX_DIR, "index.npz"))
    w = {k: z[k] for k in z.files}
    sessions = json.load(open(os.path.join(IDX_DIR, "index.json")))["sessions"]
    # generous n_samples per session (keyed by sid, as Index.__init__ expects) from the index itself
    # -- comfortably larger than the last word's end so nothing is excluded by a "missing recording".
    end = w["onset"] + w["dur"] + lbd.TAIL
    n_samples_by_sid = {}
    for si, s in enumerate(sessions):
        m = w["sess"] == si
        n_samples_by_sid[s["sid"]] = int(np.ceil(end[m].max() * SFREQ)) + 1000 if m.any() else 1000
    index = Index(IDX_DIR, n_samples_by_sid, mm_dir="UNUSED")
    assert (index.n_samples > 0).all(), "n_samples lookup by sid failed for some session"
    assert len(index.w["onset"]) == len(w["onset"]), "synthetic n_samples unexpectedly excluded real words"
    index.memmap = lambda sess: FakeMM(sess, int(index.n_samples[sess]))
    return index


def raw_zone_overlap(zones_raw, sess, t0, t1):
    z = zones_raw.get(int(sess))
    if z is None:
        return False
    z = np.asarray(z)
    return bool(np.any((z[:, 0] < t1) & (z[:, 1] > t0)))


def run_sampler(index, n_draws, seed=0):
    """Capture (sess, a/SFREQ, b/SFREQ) for each crop TrainCrops actually yields, by wrapping
    lb.data.make_example (the function TrainCrops.__iter__ calls) to record the exact sample
    window [a,b) cut from the memmap, tagged with the session id carried on the FakeMM."""
    recs = []
    orig_make_example = lbd.make_example

    def wrapped(mm, t0, t1, onsets, labels, v50):
        a = int(round(t0 * SFREQ))
        b = min(int(round(t1 * SFREQ)), a + MAX_T)
        recs.append((mm.sess, a / SFREQ, b / SFREQ))
        return orig_make_example(mm, t0, t1, onsets, labels, v50)

    lbd.make_example = wrapped
    try:
        tc = TrainCrops(index, seed=seed)
        it = iter(tc)
        for _ in range(n_draws):
            next(it)
    finally:
        lbd.make_example = orig_make_example
    return recs


def main():
    print("Building Index with real index.npz/index.json and fake (zero) session data ...")
    index = build_index_with_fake_data()
    zones_raw = {int(k): v for k, v in json.load(open(os.path.join(IDX_DIR, "index.json")))["zones"].items()}
    n_zone_sessions = len(zones_raw)
    n_zones = sum(len(v) for v in zones_raw.values())
    print(f"zones: {n_zones} exclusion windows across {n_zone_sessions} sessions (all TIMIT/MOCHATIMIT)")

    N = 200_000
    print(f"\n=== Normal sampler (real Index.in_zone guard), {N} draws ===")
    recs = run_sampler(index, N, seed=0)
    at_risk = [r for r in recs if int(r[0]) in zones_raw]
    overlaps = [r for r in at_risk if raw_zone_overlap(zones_raw, *r)]
    print(f"accepted crops: {len(recs)}; from a zone-bearing session: {len(at_risk)} ({len(at_risk)/len(recs):.2%})")
    print(f"independently-checked overlaps with a val/test zone: {len(overlaps)}")
    if overlaps:
        for r in overlaps[:10]:
            print("  OVERLAP:", r)

    print(f"\n=== Positive control: Index.in_zone forced to return False (guard disabled) ===")
    orig_in_zone = Index.in_zone
    Index.in_zone = lambda self, sess, a, b: False
    try:
        recs2 = run_sampler(index, N, seed=1)
    finally:
        Index.in_zone = orig_in_zone
    at_risk2 = [r for r in recs2 if int(r[0]) in zones_raw]
    overlaps2 = [r for r in at_risk2 if raw_zone_overlap(zones_raw, *r)]
    print(f"accepted crops: {len(recs2)}; from a zone-bearing session: {len(at_risk2)} ({len(at_risk2)/len(recs2):.2%})")
    print(f"independently-checked overlaps with a val/test zone (guard disabled): {len(overlaps2)} "
          f"({len(overlaps2)/max(1,len(at_risk2)):.2%} of at-risk draws)")
    for r in overlaps2[:5]:
        print("  example overlap (guard disabled):", r)

    print("\n=== Verdict ===")
    ok = len(overlaps) == 0
    control_fires = len(overlaps2) > 0
    print(f"zone guard holds with 0 overlaps in {len(recs)} draws: {ok}")
    print(f"positive control fires (proves the overlap test is sensitive): {control_fires}")
    assert control_fires, "positive control did not fire -- overlap test may be vacuous, redo with a stronger control"
    assert ok, "TrainCrops produced a crop overlapping a held-out val/test zone -- split leakage"


if __name__ == "__main__":
    main()
