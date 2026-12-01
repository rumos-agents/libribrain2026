# LibriBrain 2026 — Deep track plan

Deadline: Kaggle closes 2026-10-16 12:00 UTC (site says 15 Oct AoE). Account has not yet accepted
the rules (`userHasEntered: False`). Public LB top on 2026-10-04: 0.765; reference baseline 0.732.

## What we know about the holdout (see inspect_holdout*.log, split_feasibility.log, onset_precision.log)

- 960 rows: 868 words inside 156 sentences (1–9 words, median 5, ≤4.12 s) + 92 isolated 1 s words.
  ~90% of rows have sentence context.
- Public and final leaderboard = two disjoint partitions of these same 960 rows (paper, §1.x).
  How rows are assigned to the partitions is not published. ~5–15 rows/word per partition → noisy.
- Holdout sentences look like they are made only of the 50 vocab words (onset gaps match
  consecutive natural-speech words). Training sentences almost never are (0–4% all-vocab).
- No isolated-word analogue exists in training (vocab words with ≥0.5 s silence both sides ≈ 0).
- Units/channel order/filtering match training; per-window scale matches. Normalise per window or
  per recording with robust stats, never with whole-session std (drift inflates it ~2.5×).
- Onsets come from a forced aligner (10 ms grid, same in train and holdout); expect 10–30 ms
  boundary error, larger for short function words. Use onset jitter augmentation.
- Primary vocab uses a curly apostrophe: `it’s`. Normalise when matching training events.

## Input representations (all linear maps of the 306 channels → computed on GPU, one cache)

| id | representation | size / moment | geometry |
|----|----------------|---------------|----------|
| R1 | 306 channels, no layout (**first**) | 306 | learned |
| R2 | 102 locations × 3 (mag, grad, grad) as 1-D image | 306 | 1-D order, 80% of index neighbours are physical neighbours, ~10% jumps at module seams |
| R3 | 2-D helmet grid, 3 × 16×16 (try 12×12), barycentric interpolation → video | 768 | true 2-D neighbours |
| R4 | 102 location tokens + 2-D coordinate embedding | 306 | true 2-D, no interpolation (transformer only) |

Sensor layout coordinates: `data/sensor_positions_clinical.npy` (MNE Vectorview-all, h5 channel order).

## Architectures (compare at matched data, recipe, compute)

| id | model | input formats |
|----|-------|---------------|
| A0 | logistic regression on downsampled window (floor) | R1 |
| A1 | 1-D ViT with conv stem, onset query tokens (**first**) | R1, R2, R4 (sentence or 1 s) |
| A2 | 1-D ConvNeXt classifier on 1 s window | R1, R2 |
| A3 | 2-D image model, time folded into channels | R3 |
| A4 | video model (factorised space-time ViT or 3-D ConvNeXt) | R3 |
| A5 | any of the above + MAE self-supervised pretraining on all raw recordings | — |

Sentence context ablation for every sequence-capable model: 1 s window only vs whole sentence.

## Shared recipe

- Output / loss (lb/train.py): one query token per word onset -> one head over the training vocab
  (50 competition words first, then top training words, then `<rare>` = 12.8% of train tokens).
  L = CE_V(p, y) + alpha * CE_51(p, y51), p = softmax over all V; CE_51 = 50 words + "other" bucket.
  - competition-word target: CE_51 = -log p(word) -> misses on the 50 cost (1+alpha)x;
  - any other target: CE_51 = -log(1 - sum_50 p) -> probability on the 50 is penalised directly;
  - frequency weights in BOTH terms: an example whose target is competition word c gets weight
    freq_c^-beta, rescaled to keep the 50-word total; others weight 1. beta=1 -> every one of the 50
    words has equal total weight (in-loss equivalent of removing the training prior; weights
    0.15..19 since freq spans 124x). beta 0 = off.
  - Scored: raw logits of the 50 (select_tau 0). tau-adjusted versions (logits - tau log train prior)
    logged only as calibration diagnostics. Rationale: balanced accuracy makes the holdout's own word
    frequencies irrelevant; only the training frequencies the model absorbed can bias its ranking.
  - Sweep: alpha in {0, 1, 4, 16}, beta in {0, 0.5, 1} (on validation).
- AdamW, warmup + cosine, wd 0.05, label smoothing 0.1, EMA, stochastic depth.
- Augment: onset jitter ±40 ms, amplitude scaling, channel dropout, mixup, random context drop.
- Three-way split, text-disjoint (text_overlap.log). Official splits are only partly usable:
  - Sherlock1 ses-11 (val) / ses-12 (test): clean (<1% 6-gram overlap with train).
  - Moth story 29 (val) / 30 (test): clean (~0%).
  - MOCHA official val (ses-2) / test (ses-3): LEAKY — 210/228 val sentences are verbatim in train,
    and val/test share 227/228 sentences. → re-split by sentence text across all 4 MOCHA sessions.
  - TIMIT: no official val/test (all sessions labelled train). 6300 utterances, 2365 distinct texts
    (SA: 2 texts read by all speakers; SX: read by ~7 speakers; SI: unique). → re-split by text:
    ~10% of SX/SI texts → val, ~10% → test, with all readings of a text in the same split; SA stays train.
  - Excluded val/test utterances are cut out of the training recordings (with their 1 s tail).
  - validation → all hyperparameter sweeps, early stopping, arm selection;
  - test → locked; evaluated only on the few finalists, never used to choose anything.
  TIMIT/MOCHA val/test are the most holdout-like (short read sentences after silence).
  Both cut like the holdout (sentence-aligned, 1 s tail), scored BAcc@10 on the 50 words, plus a
  context-free (1 s window only) variant.
- Memorisation checks:
  - log train vs val BAcc@10 every epoch; a widening gap with flat/falling val = memorising;
  - sweep capacity/regularisation (width, depth, dropout/stochastic depth, weight decay, epochs) on
    val and check the chosen value is not at a grid edge;
  - check text overlap: val/test sentences must not repeat training sentences (the holdout uses
    entirely new stimuli; a repeated text would let the model match memorised context, not brain
    signal). If Sherlock val/test re-use training text, drop those sentences from val/test.
- Select on validation, never on the public LB. ≥2 seeds before claiming a gap.

## Infrastructure

- Data (option b, decided): every GPU kernel pulls the h5 files from Hugging Face at start, full
  250 Hz, converted to fp16 memmaps on local scratch; windows cut on the fly. Sub-0 total: 95.8 GB
  float32 / 47.9 GB fp16, ~87 h (hf_sizes.log).
- Kaggle session (probe 2026-10-04, CPU kernel; GPU kernels assumed similar, unverified):
  4 CPUs, 31 GB RAM, no swap, /kaggle/working 21 GB, scratch (/, /tmp) ~1.1 TB free,
  /dev/shm 15 GB. HF download 78 MB/s single, 88 MB/s with 4 threads; h5→fp16 3.5 s per 13-min
  session. → full data in ~20 min per run (download-bound), ~0.35 GPU-h per run.
- No local GPU → Kaggle (T4/P100, ~30 h/week) unless rumo-server has one.
- Local jobs run memory-capped (`systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0`).
- IPv4 on the wired LAN needs a runtime default route (lost on reboot/reconnect):
  `sudo ip route add default via 192.168.157.6 dev enp195s0f3u1 metric 100`.

## Broad subjects as extra training data (inventory 2026-10-05)

pnpl/LibriBrain2, Sherlock1/derivatives, all subjects heard Sherlock1 ses-11 + ses-12 (same text as
sub-0's val/test sessions -> if used for training, drop Sherlock1 ses-11/12 from sub-0 val/test):
- sub-1..12: `serialised/` full sessions, ~0.9 GB float32 per subject (~40 min)
- sub-13..22: `serialised_competition/` truncated, ~0.45 GB (~20 min)
- sub-23..32: `serialised_competition/` truncated, ~0.22 GB (~10 min)
- events for all 32 subjects x 2 sessions in `events/` (index only words inside the truncated recording)
Total ~17.5 GB float32 (~16 h). Model: "main subject / other" embedding added to every token.

## Run policy (user, 2026-10-05)
- No short screening runs: every sweep arm is a full run on all data (~15-20k steps, ~5 word-epochs).
- Pack 3-4 arms per kernel to share the ~21 min data prep; run kernels in parallel where Kaggle allows.
- Order: timing control + audit -> fix leaks -> main full run + full-data zero-MEG control -> sweeps
  (sampling: sentences only / mixed / mid-sentence / single words on-off; alpha, beta; full vs 51 head;
  width/depth from rank analysis; broad subjects with/without). Matched baselines, 2 seeds for claims.
- Implemented (broad.patch, 2026-10-05): cfg `broad` (bool), `broad_subjects`, `subject_embed`
  none|binary|per_subject (added to every patch and query token), `broad_weight` (crop share; default =
  unit share ~11%). sub-29 excluded by default (event times broken). With broad on, sub-0 Sherlock1
  ses-11/12 leave val/test automatically; set `eval_exclude_broad_texts: true` on broad-OFF arms too so
  both arms are scored on the same val (Moth 29 + TIMIT/MOCHA text split: ~809 val units).
