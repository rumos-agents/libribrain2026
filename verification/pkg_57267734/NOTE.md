# Timing access and brain-only controls (submission 57267734)

**Summary: this submission also uses the timing shortcut, but less than our original entry.** Its sentence
rows come from joint decoding with several word onsets per crop, plus a fusion with the d'Ascoli reference, which
uses overlapping windows. Both expose word intervals. Its isolated-word rows and the isolated-word pre-training of
one ensemble member have no timing access. The controls below measure how much of the performance comes from MEG.

## What timing information the model can access

- **Sentence models (868 sentence rows).** One crop holds several words, with one query at each given word onset.
  The model therefore sees the intervals between onsets inside the crop: **joint decoding, so the timing shortcut is
  available.** The 60 ms onset shift and the prior correction also act on these rows.
- **d'Ascoli reference fusion (sentence rows, weight 0.75).** Overlapping word windows: **the shortcut is available.**
- **Isolated-word experts (92 isolated rows).** Each word is decoded alone from a 1 s window starting at its onset.
  In training, the MEG after the next word's onset was replaced by real pause MEG, so neither the next word's
  response nor the word's length is available. **No timing access.**
- **`curr_ph_dur_emb_s21`** was pre-trained on such processed isolated words before its sentence training.

## Brain-only controls

All on our validation and test data, unseen recordings only (Sherlock1 ses-11 run-2 and ses-12 run-2, TheMoth ses-29
and ses-30), 4,697 competition words. Balanced accuracy, top-1 / top-10, macro over words, tau = 1; chance is
2.0% / 20.0%. Code: `analysis/brain_only_eval.py` (in our repository).

### 1. Isolated decoding

Each word is decoded independently from a 1 s window starting at its onset, with no other onsets, as in the
"isolated" setting of arXiv 2609.40359.

| Model | Real MEG | Same windows, Gaussian noise input |
|---|---|---|
| **This submission's sentence ensemble (15 models)** | **7.2% / 37.5%** | 1.7% / 21.3% |
| Of which `curr_ph_dur_emb_s21` alone | 5.2% / 35.6% | 2.3% / 20.3% |
| Isolated-word experts, next word's MEG removed | 4.7% / 36.6% | 1.7% / 19.5% |

The bootstrap SD over sentence units is about 0.5 points top-1 and 1 point top-10.

### 2. Same 1,308 Sherlock1 ses-11 words against the competition reference model

Our all-data reproduction of d'Ascoli et al., decoding each word alone:

| Model | Result |
|---|---|
| Ensemble | 6.1% / 38.1% |
| d'Ascoli reference | 2.5% / 26.8% |
| **Difference** | **+3.6 points top-1 (z 2.5), +11.3 points top-10 (z 3.4)** |

### 3. Sentences: real versus noise MEG

Same chunks and onsets, validation, 2,534 words; the MEG is replaced by matched Gaussian noise. With noise, a model
can only use the onsets, i.e. timing.

| Model | Real MEG | Noise MEG | Brain contribution |
|---|---|---|---|
| Ensemble | 19.7% / 68.9% | 8.9% / 50.4% | +10.8 / +18.5 |
| `curr_ph_dur_emb_s21` | 19.0% / 68.1% | 6.1% / 43.4% | +12.9 / +24.7 |

## Limitations

- With timing removed, the ensemble does not reach the 9.5% top-1 reported for the isolated decoder of
  arXiv 2609.40359. Their split and test data differ from ours, so this is only an approximate comparison.
- On the private holdout, our zero-MEG (timing-only) submission scored 0.666, higher than our main ensemble (0.653).
  The holdout's sentence rows therefore reward timing strongly. The brain contribution above was measured on our own
  validation and test recordings.
