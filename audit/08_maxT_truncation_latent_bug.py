"""Known-answer demonstration of a latent bug: lb.data.make_example (used by TrainCrops/EvalSet, i.e.
internal train/val/test scoring) drops any query whose relative onset falls at or past the (possibly
MAX_T-capped) end of the crop:

    keep = q < (b - a) / SFREQ - 0.05

lb.data.load_holdout, for the SENTENCE source, instead does:

    x = np.clip((meg[i, :, :n_t[i]] - med) / sig, -CLIP, CLIP).astype(np.float16)
    ...
    exs.append(dict(x=x[:, :MAX_T].astype(np.float32), q=q, ...))   # x truncated, q NOT filtered

i.e. it truncates the MEG to MAX_T samples but keeps every query time as-is, including any beyond the
truncated window. audit/06 confirmed the actual subj00 holdout file never triggers this (max sentence
duration 4.12s < MAX_T=6.0s), so the bug is currently dormant. This script proves the mechanism with a
synthetic crop long enough to trigger it (known a priori: a query placed beyond the truncated MEG has
no corresponding signal, so the model is being asked a question the input cannot answer) and shows the
two code paths disagree on whether to even ask the model.
"""
import sys

import numpy as np
import torch

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/"
sys.path.insert(0, ROOT)
from lb.data import make_example, collate, MAX_T, SFREQ, CLIP, N_CH  # noqa: E402
from lb.model import ViT1D  # noqa: E402

torch.manual_seed(0)


def holdout_style_crop(x_full, onsets_s):
    """Literal re-implementation of load_holdout's sentence-source truncation (no filtering of q),
    for a synthetic (not downloaded) example -- written independently so the bug can be demonstrated
    without needing a real holdout file that happens to exceed MAX_T."""
    x = np.clip(x_full, -CLIP, CLIP).astype(np.float16)
    q = np.asarray(onsets_s, dtype=np.float32)
    return dict(x=x[:, :MAX_T].astype(np.float32), q=q, y=np.full(len(q), -1), v50=np.full(len(q), -1))


def main():
    # synthetic crop: 8 s of MEG (longer than MAX_T=6.0s), 3 word onsets at 0.5s, 2.0s, 7.5s.
    # the 7.5s word's onset is PAST the MAX_T=6.0s cap -> its MEG never reaches the model either way.
    T_full = int(8.0 * SFREQ)
    x_full = np.random.default_rng(0).normal(size=(N_CH, T_full)).astype(np.float32)
    onsets = [0.5, 2.0, 7.5]
    print(f"synthetic crop: {T_full/SFREQ:.1f}s long, MAX_T cap = {MAX_T/SFREQ:.1f}s, queries at {onsets}s\n")

    # path 1: internal train/val/test path (make_example), used by TrainCrops and EvalSet
    ex_internal = make_example(x_full, 0.0, T_full / SFREQ, onsets, labels=[0, 0, 0], v50=[0, 0, 0])
    print(f"[internal path: make_example]  kept queries: {ex_internal['q'].tolist()} "
          f"({len(ex_internal['q'])}/{len(onsets)}) -- the 7.5s query is correctly DROPPED, "
          f"never scored.")

    # path 2: holdout path (load_holdout's inline logic, reproduced for a synthetic over-length crop)
    ex_holdout = holdout_style_crop(x_full, onsets)
    print(f"[holdout path: load_holdout-style]  kept queries: {ex_holdout['q'].tolist()} "
          f"({len(ex_holdout['q'])}/{len(onsets)}) -- ALL queries are retained, including the 7.5s one, "
          f"even though x was truncated to {ex_holdout['x'].shape[1]/SFREQ:.1f}s.")

    assert len(ex_internal["q"]) < len(ex_holdout["q"]), "expected the two paths to disagree here"

    # show the model is happily asked, and answers, for the out-of-range query -- i.e. this would
    # silently enter a real submission_deep.csv row with no safeguard or warning.
    model = ViT1D(51, d=32, depth=1, heads=2, stem=(32,), stride=8)
    model.eval()
    b = collate([ex_holdout])
    with torch.no_grad():
        logits = model(b)
    print(f"\nModel forward pass on the holdout-style batch (qmask all True): logits shape {tuple(logits.shape)}")
    print(f"  logits for the out-of-range (7.5s) query (index 2): finite={torch.isfinite(logits[0,2]).all().item()}, "
          f"would be written to the submission CSV as a real probability row with NO indication that "
          f"it is not actually informed by MEG at that time.")
    assert torch.isfinite(logits[0, 2]).all(), "unexpected NaN/inf -- would at least be visibly broken"

    print("\nConclusion: load_holdout silently answers for queries beyond the MAX_T-truncated MEG; "
          "make_example (the internal eval path) silently drops them instead. The two paths are "
          "inconsistent, and the holdout path has no safeguard at all. Currently DORMANT for subj00 "
          "(audit/06: max sentence 4.12s < 6.0s), so no wrong predictions are produced by the actual "
          "data today -- this is a latent/structural bug, not a measured effect on the current holdout.")


if __name__ == "__main__":
    main()
