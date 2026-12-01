"""Check item 3 (eval_units chunking) and item 7 (anything else that would make a val number not
mean what it says): how representative is the "sentence mode" val/test eval of the actual holdout
sentence structure, and how often does the MAX_T=6s crop cap bite (triggering the query-drop + the
evaluate() corpus-alignment fallback to 'all')?

Uses lb.data.eval_units (real production code) against the real index.npz/index.json, and the local
holdout sentence npz for the ground truth comparison. No MEG needed -- everything here is onset/dur
arithmetic, done directly from the index.
"""
import json
import os
import sys

import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.data import Index, eval_units, MAX_T, TAIL, SFREQ  # noqa: E402

IDX_DIR = os.path.join(ROOT, "data/index")


def build_index_generous():
    meta = json.load(open(os.path.join(IDX_DIR, "index.json")))
    sessions = meta["sessions"]
    z = np.load(os.path.join(IDX_DIR, "index.npz"))
    w = {k: z[k] for k in z.files}
    end = w["onset"] + w["dur"] + TAIL
    n_samples_by_sid = {}
    for si, s in enumerate(sessions):
        m = w["sess"] == si
        n_samples_by_sid[s["sid"]] = int(np.ceil(end[m].max() * SFREQ)) + 1000 if m.any() else 1000
    return Index(IDX_DIR, n_samples_by_sid, mm_dir="UNUSED")


def main():
    index = build_index_generous()
    meta = json.load(open(os.path.join(IDX_DIR, "index.json")))
    sessions = meta["sessions"]
    w = index.w

    # --- words-per-unit distribution, by corpus, train vs val/test ---
    print("=== words-per-unit distribution (all units, by corpus) ===")
    corpus = np.array([sessions[s]["task"] for s in index.unit_sess])
    corpus = np.where(np.char.startswith(corpus.astype(str), "Sherlock"), "Sherlock", corpus)
    for c in sorted(set(corpus)):
        ln = index.unit_len[corpus == c]
        print(f"  {c:11s} n_units={len(ln):6d}  words/unit: median {np.median(ln):.0f}  "
              f"mean {ln.mean():.1f}  p90 {np.percentile(ln,90):.0f}  max {ln.max()}  "
              f"frac >8 words {np.mean(ln>8):.1%}")

    # --- holdout ground truth for comparison ---
    hs = np.load(os.path.join(ROOT, "data/holdout/subj00_holdout01_sentence.npz"))
    nwords = hs["word_mask"].sum(1)
    print(f"\n  HOLDOUT sentences: n={len(nwords)}  words/sentence: median {np.median(nwords):.0f} "
          f"mean {nwords.mean():.1f} max {nwords.max()}  (all holdout sentences are <= their own true length)")

    # --- eval_units sentence-mode chunking: how many chunks are true sentence starts vs mid-unit? ---
    print("\n=== eval_units(mode='sentence', max_words=8) chunk alignment, val/test splits ===")
    for split, name in [(1, "val"), (2, "test")]:
        items = eval_units(index, split, "sentence", max_words=8, seed=1)
        # recover, for each item, whether its slice starts at its unit's own start (true sentence
        # boundary) or mid-unit (a continuation chunk -- not how the holdout is ever structured)
        is_start = []
        durations = []
        for sess, t0, t1, sl in items:
            # unit start sample index for this slice: compare sl.start to the unit_start whose
            # unit contains sl.start (find via searchsorted on unit_start)
            ui = np.searchsorted(index.unit_start, sl.start, side="right") - 1
            is_start.append(sl.start == index.unit_start[ui])
            durations.append(t1 - t0)
        is_start = np.array(is_start)
        durations = np.array(durations)
        n_over = int((durations > MAX_T / SFREQ).sum())
        print(f"  {name}: {len(items)} sentence-mode eval items; {is_start.sum()} ({is_start.mean():.1%}) "
              f"start at a true unit boundary, {(~is_start).sum()} are mid-unit continuation chunks "
              f"(unit had >8 words); duration range [{durations.min():.2f},{durations.max():.2f}]s; "
              f"items exceeding MAX_T={MAX_T/SFREQ:.1f}s (would drop tail queries + trigger the "
              f"per-corpus breakdown fallback to 'all'): {n_over}")

    # --- trainsub sanity: eval_units(split=0, ...) really draws only from unit_split==0 ---
    print("\n=== trainsub sanity ===")
    items0 = eval_units(index, 0, "sentence", max_units=300, seed=1)
    sess_of_items = [sess for sess, *_ in items0]
    units_touched = set()
    for sess, t0, t1, sl in items0:
        ui = np.searchsorted(index.unit_start, sl.start, side="right") - 1
        units_touched.add(ui)
    bad = [u for u in units_touched if index.unit_split[u] != 0]
    print(f"  trainsub eval draws from {len(units_touched)} units; units NOT labelled split==0 (train): {len(bad)}")
    assert not bad, "trainsub eval set includes non-train units"


if __name__ == "__main__":
    main()
