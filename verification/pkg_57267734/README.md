# LibriBrain 2026, Deep track: verification package for Kaggle submission 57267734

Submitted file: `sub_ph14s21_dasc075_avail1.5_shift0.06_t1_isoens.csv` (2026-10-16 11:39 UTC), included here as
`submission.csv`. Everything below is the model as it existed at the deadline; nothing was retrained or modified.
`MANIFEST.sha256` lists a hash for every file.

## What the submission is

| Rows | Model |
|---|---|
| 868 sentence rows | Equal-weight mean of the prior-corrected (tau = 1) 50-word log-softmax of **15 sentence models** (`checkpoints/sentence/`), sentence onsets shifted 60 ms earlier, plus the d'Ascoli et al. reference reproduction's scores (`checkpoints/dascoli/holdout_dascoli_scores.npz`, row z-scored, weight 0.75) on rows with at least 1.5 s of MEG after the onset |
| 92 isolated-word rows | Mean of **3 isolated-word experts** (`checkpoints/isolated/`), tau = 1, no d'Ascoli |

Sentence models: 3 phoneme-auxiliary models (`ph1`, `ph1_10p_s0/s1`), 11 phoneme-auxiliary seeds of the same recipe
(`ph_base_s0/s1`, `ph_fill_s10`..`s18`), and `curr_ph_dur_emb_s21`. That last one is curriculum-trained: first
isolated single words only, then sentences with phoneme, word-duration and contextual-embedding auxiliary losses.
The architecture is a convolutional MEG stem plus a transformer, with one query per word onset and a 2001-way head
(`code/lb/model.py`). The exact training configuration of every checkpoint is in `configs/<name>.json` (copied from
the checkpoint).

## Checkpoints

The checkpoints are too large for git, so they are attached to this repository's GitHub release `v1-submission-57267734`
as `checkpoints_sentence.tar`, `checkpoints_isolated.tar` and `checkpoints_dascoli.tar`. Unpack all three in the
repository root, which creates `checkpoints/`, then check the files with `sha256sum -c MANIFEST.sha256`.

## Reproduce the submission (CPU, about 2 minutes)

```bash
cd code
python -m pip install torch numpy pandas   # tested with torch 2.11, numpy 2.x, Python 3.14
python analysis/make_submission.py --out ../repro.csv --tau-sent 1 --tau-word 1 --shift-sent 0.06 \
  --extra-scores ../checkpoints/dascoli/holdout_dascoli_scores.npz --extra-w-sent 0.75 --extra-w-word 0 \
  --extra-min-avail 1.5 \
  --word-ckpts ../checkpoints/isolated/expert0.pt,../checkpoints/isolated/expert1.pt,../checkpoints/isolated/expert3.pt \
  ../checkpoints/sentence/{ph1,ph1_10p_s0,ph1_10p_s1,ph_base_s0,ph_base_s1}.pt \
  ../checkpoints/sentence/ph_fill_s{10,11,12,13,14,15,16,17,18}.pt ../checkpoints/sentence/curr_ph_dur_emb_s21.pt
cmp ../repro.csv ../submission.csv && echo identical
```

The holdout files are downloaded from Hugging Face (`pnpl/LibriBrain-Competition-2026`) into `code/data/work/holdout`
on first use. We checked that this command reproduces `submission.csv` byte for byte.

## Training

- **Data:** `lb/build_index.py` and `lb/data.py` build the word index and memmaps from the LibriBrain100 subject-0
  sessions. Sherlock1 ses-11 run-2 is validation, ses-12 run-2 is test, plus held-out TIMIT/MOCHA zones.
- **Sentence models:** `python -m lb.kernel_main <config.json>`. The run settings are in `configs/<name>.json`.
  `curr_ph_dur_emb_s21` was trained in two runs: phase 1 had `mix {single: 1}` and `splice_single` (single-word
  crops, with the MEG after the next word's onset replaced by real pause MEG); phase 2 started from phase 1 with
  `init_ckpt` and used phoneme, duration and embedding auxiliary losses. Selection is by validation loss with early
  stopping.
- **Isolated-word experts:** `analysis/iso_expert.py` fine-tunes a trained sentence model on single-word windows
  processed the same way (1 s from the onset, the next word's MEG replaced by pause MEG), on CPU:
  - `expert0`: from `ph1_10p_s0`, 40 minutes;
  - `expert1`: from `ph1_10p_s1`, 14 minutes, seed 1;
  - `expert3`: from `emb1_s0`, 14 minutes, seed 3.

  See `INIT`, `SEED` and `OUT` in the script.
- **d'Ascoli reproduction:** `code/dascoli_ref` holds our run script (`run.py`), a patch file against the upstream
  `neuralset` code of d'Ascoli et al., and a `README.md`. The upstream code itself is not included and is used under
  its own licence. The model was trained on all subject-0 data; its weights are in
  `checkpoints/dascoli/best_state_dict.pt`.

See `NOTE.md` for what timing information each part can access, and for our brain-only controls.
