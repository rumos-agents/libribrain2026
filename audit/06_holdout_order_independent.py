"""Independent re-verification of lb.data.load_holdout()'s row order and onset values against
pnpl's own canonical LibriBrainCompetitionHoldout (the host's source of truth for submission row
order). Written from scratch (does not import or reuse checks.py's check_holdout): re-derives the
expected flat ordering directly from the raw subj00 npz files using the same rule pnpl documents
(sentences before words; within a sentence, word_mask valid slots in stored order; within word file,
stored order) and cross-checks against both the pnpl loader's metadata and lb.data.load_holdout.

Also checks something checks.py does not: that every single holdout query actually has its claimed
onset placed so a MAX_T=6s crop (lb.data.MAX_T) can supply useful content up to that onset (bearing on
the eval item 'queries dropped by the MAX_T cap' -- see audit/08 for the direct demonstration of what
happens when that is violated).
"""
import os
import sys

import numpy as np

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.data import load_holdout, MAX_T, SFREQ  # noqa: E402

HOLDOUT_DIR = os.path.join(ROOT, "data/holdout")


def own_canonical_order(sentence_npz, word_npz):
    """Re-derive the flat (source, epoch, word_idx, onset_s) list straight from the raw npz arrays,
    independently of both lb.data.load_holdout and pnpl.competition.holdout."""
    s = np.load(sentence_npz)
    onset, mask, n_t = s["word_onsets_s"], s["word_mask"], s["sentence_n_times"]
    rows = []
    for si in range(mask.shape[0]):
        for wi in np.nonzero(mask[si])[0]:
            rows.append(("sentence", si, int(wi), float(onset[si, wi]), int(n_t[si])))
    w = np.load(word_npz)
    for ei in range(w["meg"].shape[0]):
        rows.append(("word", ei, -1, 0.0, w["meg"].shape[2]))
    return rows


def main():
    sentence_npz = os.path.join(HOLDOUT_DIR, "subj00_holdout01_sentence.npz")
    word_npz = os.path.join(HOLDOUT_DIR, "subj00_holdout2_word.npz")
    mine = own_canonical_order(sentence_npz, word_npz)
    print(f"own re-derivation: {len(mine)} rows "
          f"({sum(1 for r in mine if r[0]=='sentence')} sentence, {sum(1 for r in mine if r[0]=='word')} word)")

    from pnpl.competition import LibriBrainCompetitionHoldout
    # pnpl expects <data_path>/COMPETITION_HOLDOUT/subjNN_*.npz; point it at a local dir of symlinks
    # to our already-downloaded data/holdout files so no network access / re-download happens.
    pnpl_data_path = os.path.join(ROOT, "audit/dl/holdout_pnpl")
    h = LibriBrainCompetitionHoldout(subjects=[0], data_path=pnpl_data_path, download=False)
    print(f"pnpl canonical loader: {len(h)} rows")
    assert len(h) == len(mine), (len(h), len(mine))
    for i, (my_row, md) in enumerate(zip(mine, h.metadata)):
        src, epoch, word, onset_s, _ = my_row
        assert md["source"] == src, (i, md, my_row)
        assert md["epoch"] == epoch, (i, md, my_row)
        if src == "sentence":
            assert md["word"] == word, (i, md, my_row)
            assert abs(md["onset_s"] - onset_s) < 1e-6, (i, md, my_row)
    print("own re-derivation matches pnpl canonical metadata row-for-row (source, epoch, word, onset).")

    exs, n_rows = load_holdout(HOLDOUT_DIR)
    lb_onsets = [float(t) for e in exs for t in e["q"]]
    assert n_rows == len(mine) == len(lb_onsets), (n_rows, len(mine), len(lb_onsets))
    my_onsets = [r[3] for r in mine]
    max_err = max(abs(a - b) for a, b in zip(lb_onsets, my_onsets))
    print(f"lb.data.load_holdout row count {n_rows} matches; max |onset diff| vs own re-derivation: {max_err:.2e}s")
    assert max_err < 1e-5

    # MAX_T sufficiency: for every sentence-source row, does the model actually get to see the MEG
    # up to (at least) that word's own onset, given lb.data's MAX_T=6s crop cap?
    s = np.load(sentence_npz)
    n_t = s["sentence_n_times"]
    dur_s = n_t / SFREQ
    print(f"\nsentence clip durations: max {dur_s.max():.3f}s, n sentences > MAX_T ({MAX_T/SFREQ:.1f}s): "
          f"{(n_t > MAX_T).sum()} of {len(n_t)}")
    onset = s["word_onsets_s"]
    mask = s["word_mask"]
    worst_tail = (onset[mask] - MAX_T / SFREQ).max()  # how far PAST the cap the latest onset sits, if any
    print(f"latest word onset across all sentences: {onset[mask].max():.3f}s "
          f"(MAX_T cap is {MAX_T/SFREQ:.1f}s; margin {MAX_T/SFREQ - onset[mask].max():.3f}s)")
    if (n_t > MAX_T).any() or worst_tail > 0:
        print("WARNING: some holdout sentence(s) exceed the MAX_T crop cap -- see audit/08 for what "
              "load_holdout does in that case (it does NOT drop the affected queries).")
    else:
        print("All current holdout sentences fit comfortably under MAX_T: the missing-query-filter bug "
              "in load_holdout (see audit/08) is currently DORMANT for this exact holdout file, not "
              "currently causing wrong predictions -- but it is still a latent bug in the code.")


if __name__ == "__main__":
    main()
