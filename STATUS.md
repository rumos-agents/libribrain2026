# STATUS (read on every wake-up; keep current)

On EVERY wake-up, first: `date`, then `cd /home/rumo/Work/python/competitions/libribrain2026 &&
.venv/bin/python kaggle/status.py` (prints NOW, checks every registered Kaggle run, fetches finished
ones, flags OVERDUE). Compare the time against every "expected by" below (runs AND subagents). Anything
overdue = assume a command/poller/run went wrong: investigate (kernel log, `kaggle kernels status`,
background task output) before doing anything else. Then act on "Next action".
After every push: `.venv/bin/python kaggle/status.py add <slug> <dest> "<purpose>" <expected_min>` and start
`kaggle/wait_fetch.sh <slug> <dest> <max-min>` in the background (wakes the agent on finish).

## In flight (updated 2026-10-13 00:20)
- Kaggle `libribrain-hero-aug` (pushed 00:19): broad subjects (binary embed) + phoneme 1.0 + AUGMENTATION:
  crop_jitter 0.15, per-word q_jitter sd 0.04, common q_shift U(+-0.08), long multi-sentence crops (10-20 words,
  25%), mix single .15/start .35/mid .25/long .25; 5 h budget; saves best/best_word/preds every eval. Exp ~06:30.
- Kaggle `libribrain-hero-noaug` (pushed 00:19): identical without the new augmentation (matched control).
- Nothing local. On wake-up: kaggle/status.py (fetches). Deadline 2026-10-16 12:00 UTC.

## Next action
0. (done) Loader bench on all 87 h: buffered ~11 batches/s steady (old random reads 0.07); eval preload 56 s.
3. When full2 runs land (val_preds saved; use val_sentstart): analysis/summarize.py on all 4 arms (loss comparison, train-val gap, val loss
   curve, word_epochs), analysis/rank.py (dW rank) -> decide width/depth; zero_meg gap on full data.
   (k1/k2 predate val_sentstart + val_preds saving: use val_sentence there.) Later runs also save
   val_preds_best/last.npz -> analysis/per_word.py (per-word recall, freq bias, confusions).
   Live progress of running kernels: kaggle/status.py shows a LIVE line (kaggle kernels logs -f).
4. READY: bundle kaggle/bundles/libribrain-full3-k3 (configs/full3_k3.json; broad=true at kernel level ->
   all arms share the matched val without Sherlock1 ses-11/12): iso (pure MEG decoder, single-word crops
   only), iso_broad_bin, nobroad (base), broad_bin (base+broad). AUTO-LAUNCH armed (launch_when_free.sh, blocking on full2-k1) -> pushes when k1 ends (~09:15); then start its poller (max ~360 min).
   Then: analysis/fusion.py <iso val_preds> <zero-MEG or base val_preds> (late fusion MEG x timing).
   Still to design after full2 results: isolated-word specialist (A0 / high single share) + per-source tau.
   Then remaining full-length sweep kernels (PLAN.md "Run policy"): sampling mixes (start-only/mixed/mid/no-single),
   head 51 vs full, alpha/beta from step 3, width/depth, broad on/off; 2 seeds where differences matter.

## Results so far
- GPU smoke (old loss, 15.7 h, 3k steps, single seed): A1 val sentence BAcc@10 0.52 was max over tau
  (RETRACTED as headline; tau0 0.46, tau1 0.52), isolated 0.27; A0 0.30 / 0.29; train-sent A1 0.72. Chance 0.20.
- Rank (smoke A1): weight updates use ~half the available rank; 90% of update energy in 27-146 of 384
  dims -> width not binding at this scale (preliminary).
- Timing control (15.7 h, alpha 4 beta 1, 3k steps): A1 val sentence 0.409 vs zero-MEG 0.275 (timing only);
  zero-MEG isolated words exactly 0.200 (no leak in word path). MEG adds +0.134 over timing.
  New loss (a4b1) looked ~0.1 worse than old plain loss on the same subset (unmatched) -> tested in full runs.
- Rank (ctrl A1_meg, 15.7 h): mean dW effrank/max 0.47; r90 26-51 of 384 in encoder, 9-10 in head.
  Instrument check: zero-MEG stem moved 3% (weight decay only, no gradient) as expected.
- Full runs k1/k2 (first attempt): I/O-bound, 0.08-0.09 it/s vs 6.9 on the 15.7 h subset. Cause: data
  (47 GB fp16) exceeds RAM (31 GB); channel-major memmap => each random crop = 306 small cold reads.
  Fix: session-buffered sampler (whole-session sequential reads, uniform-per-unit verified, check 8) and
  RAM-preloaded eval sets. Kaggle max 2 concurrent GPU sessions.
- Local re-eval of ctrl checkpoints on Sherlock1 ses-11 (analysis/eval_local.py; reproduces Kaggle's
  per-corpus 0.425 -> instrument OK): A1_meg sentstart 0.429 / sentence 0.426 / isolated 0.160;
  zero-MEG 0.248 / 0.259 / 0.170 (constant predictor; chance <0.20 here as some words are absent).
  => on Sherlock, isolated-word decoding is at chance; all MEG gain comes with sentence context.
  Isolated-mode outputs are near-constant (good/new/are/she in top-10 for ~70% of inputs; have/my/has
  never). beta=1 removed frequency bias (corr(log freq, recall@10) = -0.1).
  Per-class n on one session is small (641 tokens / 44 classes) -> per-word numbers are noisy.
- LOSS RESULT (paired, same Sherlock1 ses-11 val items, same data/steps/sampling, single seed):
  plain CE + post-hoc tau 1: sentstart 0.543 / sentence 0.531; alpha4 beta1 raw: 0.429 / 0.426 (-0.11).
  -> in-loss frequency weighting hurts; default back to plain CE (alpha 0, beta 0, select_tau 1).
  Isolated words: plain A1 tau0 0.255 / tau1 0.173; A0 linear 0.29 (best isolated model).
  -> choose tau separately for sentence vs isolated holdout rows; consider A0-like model for isolated rows.
- Holdout prediction diversity (analysis/holdout_preds.py on old submission CSVs): A1 isolated rows use
  only 6-9 distinct top-1 words and 17/50 words never appear in any top-10 (structural zero recall);
  A0 isolated: 28 distinct, 0 never. A1 sentence rows: rare-in-training words (new, always, people,
  really) flood the top-10 after tau=1 (new in 78% of rows) -> possible over-correction on the all-vocab
  holdout. Implications: A0-like/specialist model for the 92 isolated rows; hedge tau in (0, 1).
- full2 training speed on Kaggle: ~4.5 it/s average (dips at session reloads), vs 0.08 before the fix.
- full2 arms hit the 70-min per-arm budget at ~14k of 18k steps with LR still ~12% of peak (not annealed);
  same for all arms (comparisons fair, absolute numbers somewhat low). FIXED for later kernels: LR schedule on
  progress = max(step/steps, elapsed/budget) -> always anneals to 0 when the run ends (tested). full3 bundle rebuilt.
- full2 curves (live, sentstart tau1 selection score): seed0 0.518/0.628/0.620/0.640/0.625/0.638 at 2k..12k;
  seed1 0.497/0.557/0.597/0.607/0.618; val loss still falling; isolated tau0.5 rising 0.25 -> 0.32.
- RESULT full2 base (plain CE, tau1, all 87 h, ~13.8k steps, budget-truncated, LR not annealed):
  seed0 val_sentstart 0.665, seed1 0.653 -> 0.659 +- 0.006 (2 seeds). Best = last checkpoint, val loss
  still falling -> not converged. Isolated (tau0.5) 0.31-0.34. (Organisers' baseline 0.732 is on the holdout,
  a different set; not directly comparable.)
- !! TIMING CONFOUND (full data, whole-sentence crops): zero-MEG val_sentstart 0.565 @2k, 0.583 @4k vs MEG
  base 0.518 @2k, 0.628 @4k (subset/old sampling zero-MEG was 0.275). Parity check: val/holdout/train crops
  expose the same timing (all onsets + last offset via 1 s tail); zero-MEG isolated = 0.200 exactly -> not a
  leak, a strong sentence-rhythm prior. MEG adds only ~+0.05 in sentence mode; isolated words carry the clean
  MEG signal (0.34 vs 0.20). Prior learned on natural text may not transfer to the all-vocab holdout.
  -> report per arm: MEG gain over matched zero-MEG + isolated accuracy; holdout agreement MEG vs zero-MEG.
- Timing-only GBM (analysis/timing_baseline.py, no MEG/no NN, 8 timing features, 16 s): val sentstart
  BAcc@10 0.566 (tau1); own duration alone 0.427; position/length alone 0.327. Confirms the zero-MEG network
  (0.583 @4k). MEG gain in sentence mode ~+0.08-0.10 (base 0.665). Use as free per-arm reference.
- !! zero-MEG network @12k: 0.651 vs MEG base 0.638 @12k (final 0.665): in sentence mode MEG adds ~nothing at
  the tau1 selection metric -> shortcut learning (timing easy, MEG weak). NEW STRATEGY: separate pure-MEG decoder
  (single-word crops only; also the isolated-row model) + timing model, late fusion per word (analysis/fusion.py).
  val_preds now also store word indices (*_widx) for alignment.
- full2 finals (single seed unless noted; base = mean of 2 seeds; sel = val_sentstart tau1, iso = val_word tau0.5):
  base plain      sel 0.659 (0.665/0.653)  sent.5 0.655  iso 0.323  steps ~13.8k
  zero-MEG        sel 0.651 best / 0.638 final  sent.5 0.60  iso 0.200
  mix_start       sel 0.640  sent.5 0.629  iso 0.319  (11.4k steps)
  a4b0 (alpha 4)  sel 0.637  sent.5 0.610  iso 0.237  -> alpha hurts, esp. isolated. Dropped.
  mix_single40    sel 0.642  sent.5 0.628  iso 0.313  -> more singles do not improve isolated decoding.
  => plain CE + mixed sampling remains best on every axis.
- GPU quota 08:02: 15.4 h used / 30 (reset 2026-10-10 00:00 UTC). ~12 h left after full2 -> k3 (~5.2 h) + at most one
  more 4-arm kernel before the reset. Second slot held until A0/head51 results + fusion analysis.
- 08:46: phoneme auxiliary loss implemented (lb/phonemes.py; 41 phonemes + none; frame labels at patch
  rate; cfg phoneme_aux = weight). Verified frames vs events ("Book" = b-uh-k at 19.56 s). Smoke + checks OK.
  AUTO-LAUNCH armed for full3-k4 (blocking on full2-k2): iso_ph05, ph05, ph1, plain_seed2; matched val via
  eval_exclude_broad_texts (same val as k3). k3+k4 ~10.4 GPU-h of ~12 left before the 10 Oct reset.
- head51 @6k: 0.484 vs base ~0.61 -> full-vocabulary labels matter (rare words teach MEG decoding).
- A0 on full data weak (iso 0.27 @8k) -> no A0 routing for isolated rows.
- full2 per corpus (val_sentence): MEG gain over zero-MEG: Moth +0.10, Sherlock +0.06, TIMIT +0.03, MOCHA -0.02.
- Fusion (analysis/fusion.py, LLR form; full2 preds with reconstructed widx, labels verified): timing (zero-MEG)
  0.651 + base's isolated MEG decoder -> 0.651 at best tau (no gain). Joint sentence model 0.665. Isolated 1 s
  windows partly carry timing (next-onset response) -> redundant with the timing model.
- tau curves (base, val): sentstart best tau 0.75 (seed0 0.676) / 1.0 (seed1 0.653); isolated best 0.75/1.0 overall,
  but words next to silence prefer tau 0-0.5 (sentence-final 0.304@0.5 vs 0.272@1; sentence-initial 0.368@0 vs
  0.280@1) -> holdout isolated rows (silence around) use lower tau. Plan: tau_sent 0.75, tau_word 0.5.
- 2-seed ensemble (avg log-softmax): sentstart 0.667-0.672 (seeds 0.653-0.676), isolated 0.333-0.357: ~+0.01.
- Candidate submission (NOT submitted): submissions/cand1_base2seeds_t075_t05.csv via analysis/make_submission.py.
  Isolated holdout rows still collapse (15 words never in any top-10; near-uniform output): domain shift (words
  presented in silence). Idea: train/weight words with silence around (sentence-initial/final).
- Waiting on user: accept competition rules on Kaggle; OK to submit a calibration candidate.
- 10:22 PUBLIC LB: plain CE seed0 0.618, timing-only (zero-MEG) 0.643 (same settings, tau 0.75/0.5). MEG model
  not better than timing on the holdout. User hypothesis: architecture can't read MEG. Evidence agrees (isolated
  0.32 for A1 on 87 h vs 0.29 for linear A0 on 15 h; pure-MEG A1 plateaus 0.27; phoneme aux 0.29-0.30).
- Organisers' recipe (MEG-XL repo config): 0.1-40 Hz -> 50 Hz (MNE resample => effective <=25 Hz), window -0.5..+2.5 s,
  spatial attention + subject layer + dilated conv; contrastive T5 targets. Reference 0.732 is on TEST splits.
- NEW fronts in lb/model.py + lb/brain.py (cfg front: conv | lp_conv | brain; default conv unchanged, verified):
  LowpassDecimate (anti-alias cutoff capped at 0.9 x new Nyquist; verified response), SpatialAttention over sensor
  positions, DilatedBlocks w/ GLU. make_bundle now ships data/sensor_positions_clinical.npy.
- LOCAL (CPU, no quota) front comparison running: pure-MEG isolated task, Sherlock2 (12 ses) + Sherlock1 ses-10 train,
  Sherlock1 ses-11 val, d128 depth4, 6k steps/45 min each: conv250 vs lpconv50 vs brain50 -> runs/local_front.log
- 10:40 FOUND: org repos neural-processing-lab/dascoli-word-decoding (reference model, LibriBrain100 grid: train
  Sherlock1 1-10, val 11, test 12; 3 s windows [0,3]; SimpleConvTimeAgg + Transformer; SigLIP to T5-large) and
  neural-processing-lab/SimpleB2T ("Removing Timing Shortcuts Improves Non-Invasive Brain-to-Text", arXiv 2609.40359:
  overlapping word windows leak timing; remedy = isolated word decoder + repeats + LM). Clones in scratchpad.
- Pipeline check (user request): (a) subagent packaging the d'Ascoli reference as Kaggle kernel kaggle/dascoli_ref/
  (no push); (b) matched A1 on the same split, local CPU: configs/matched_sherlock1.json (data prep running ->
  runs/matched_prep.log). Compare val Sherlock1 ses-11 BAcc@10 (sentence + isolated).
- Local front comparison running (runs/local_front.log), ~6.7 it/s, ~15 min/arm.
- KEY (analysis/duration_vs_meg.py, val isolated words n=4108): duration-only GBM (gap to next onset, own aligned
  duration, gap from previous) 0.521-0.536 vs MEG decoder 0.346; MEG+duration 0.538 (no gain). Within next-gap deciles
  MEG still 0.30-0.38 but adds nothing over own-duration -> our MEG decoding is essentially word-length decoding.
  Explains: no fusion gain, near-chance on real isolated holdout words (no duration/onset info there).
  Use this test on any new model (d'Ascoli ref, brain front, phoneme aux): gain over duration-only = real decoding.
- Memorisation check, SHERLOCK ONLY, sentence mode (trainsub Sherlock units vs val Sherlock1 ses-11), base seed0:
  train/val 0.577/0.518 (+0.06) @0.7 passes ... 0.729/0.664 (+0.06) @4.9 passes; seed1 gap +0.03..+0.09 (noisy);
  zero-MEG shows the same +0.02..+0.08 gap -> gap does not widen with training; val rises in step with train.
  No sign of memorising Sherlock text after ~5 passes. Isolated: train 0.335 / val 0.336 (no gap). Underfitting.
- LONG RUN armed (launch_when_free.sh ANY=1, TIMEOUT 25200): libribrain-full4-long = base plain CE, steps 60k /
  5 h budget (~20 passes), eval every 4k, val preds saved every eval. Launches into first free slot (k3/k4 ~14:40,
  or earlier if the user cancels k3 in the web UI).
- 11:15 USER: keep our pipeline unmodified, just train longer; nothing from d'Ascoli; do not cancel k3. -> local
  front comparison (lp_conv/brain) STOPPED after conv250 (0.346 isolated, 5 h data). lb/brain.py + front options stay
  in code (default off) but are not used. Long run (full4-long) = base config only. d'Ascoli packaging subagent: asked
  user whether to stop or keep (pending).
- full3 MATCHED val (no Sherlock1 ses-11/12), single seeds, time-budgeted + annealed:
  pure MEG iso 0.277 | +broad 0.282 | +phoneme0.5 0.292  -> broad ~0, phoneme +0.015 (isolated tau.5)
  base nobroad sel 0.604 / sent.5 0.605 / iso 0.289 / vloss 4.052 (11.8k steps)
  +phoneme 0.5 0.592 / 0.588 / 0.314 / 3.998 ; +phoneme 1.0 0.626 / 0.605 / 0.321 / 3.971  <- best so far
  Pending: plain_seed2 (noise scale) and broad_bin (~14:40).
- full3 FINAL (matched val): base seed0 0.604/0.605/0.289, base seed2 0.603/0.606/0.289 (seeds agree +-0.001);
  ph1 0.626/0.605/0.321 (+0.022 sel, +0.032 iso, lowest vloss 3.971) = best; ph05 0.592/0.588/0.314;
  broad_bin 0.603/0.595/0.276 (no gain); pure MEG 0.277, +broad 0.282, +ph05 0.292 (isolated tau.5).
- LONG RUN (full4-long, base, 57.4k steps = 20.3 passes, full val): sentence part overfits after ~7-8 passes
  (val sel peak 0.630-0.631 @2.8-8.5 passes -> 0.600 end; val loss min 4.22 @7 passes -> 4.46; train sentstart
  0.67 -> 0.90; Sherlock train/val 0.66/0.65 @3 passes -> 0.82/0.62). MEG part keeps learning: isolated tau.5
  0.27 -> 0.37-0.39 (peak ~8-15 passes), small train/val gap.
  MEG BEYOND DURATION (analysis/duration_curve.py): ~0 up to 3 passes, then +0.02..+0.037 from 4 passes on
  (peak 10 passes) -> first evidence of genuine word decoding; supports "timing first, decoding later".
  => separate stopping points (sentence rows: ~3-8 passes ckpt; isolated rows: ~10 passes) or regularise
  the sentence pathway.
- 2026-10-09 17:3x MEMORISATION PROBE running locally (runs/mem_probe.log, configs/mem_probe.json): pure-MEG single
  1 s windows, train Sherlock1 ses-9+10 (1699 competition words), val ses-11, 6000 steps (~100 passes), arms:
  reg (prod dropout/wd) | noreg | bigfront_noreg (stem 1024 + 4 extra residual conv blocks; MEG front-end 7.9M vs 1.8M).
  Question: can the MEG pathway fit its own training words (long run: only 0.39 train isolated after 20 passes)?
  New cfg options: stem (first conv width list), stem_extra (residual conv blocks at token rate); defaults unchanged.
- MEMORISATION PROBE (final-b, 2 Sherlock sessions, 1699 words, pure MEG): reg and noreg both reach train isolated
  1.000 by ~1500-2000 steps (~25 passes) while val stays at chance (0.20-0.23); bigfront same -> expressivity is NOT
  the bottleneck; per-window word signal is weak, generalisation needs data. Zero-MEG control (full2) cannot fit
  train isolated (0.18-0.20) -> memorisation is from MEG, no non-MEG leak.
- New cfg `input_noise` (sigma, robust-z units, training crops only). User wants bitter-lesson (generic) levers.
- RETRACTION + KEY RESULT (analysis/memo_source.py on full4-long best.pt @8.5 passes, Sherlock sentstart, tau1):
  train/val: real MEG 0.762/0.648 (+0.114) | MEG zeroed 0.445/0.432 (+0.013) | MEG swapped 0.608/0.591 (+0.016).
  -> the sentence-mode overfitting is MEMORISED MEG of training sentences, NOT timing (earlier claim retracted).
  True-MEG gain on val +0.06 (vs swapped), on train +0.15. Input-noise regularisation targets this directly.
- ALIGNMENT: onset-locked response holdout vs val: 1st word lag -72 ms (corr 0.65), later words larger/less
  reliable. Method calibrated (analysis/onset_lag_calib.py: recovers known shifts, bias ~-13 ms at word 1) ->
  holdout sentence onsets ~60 ms late. Model-confidence scan FAILED calibration (discarded).
  LB: phoneme ensemble tau1 0.614 -> with sentence onsets shifted -60 ms 0.633 (+0.019). Timing-only 0.643.
- Noise probe (CPU): sigma 0/1/2 -> train memorisation 0.97/0.92/0.85, val 0.23/0.20/0.21: white noise does not help.
- Phoneme 10-pass runs (full val): best sel 0.650 (s0, 7.1 passes) / 0.661 (s1, 4.9); iso tau1 up to 0.40 (10.6).
- Augmentation implemented (lb/data.py TrainCrops: long mode, q_shift; cfg crop_jitter/q_jitter/q_shift/long_words);
  known-answer check 9 in checks.py.
- Kaggle submission limit for this competition: 10 per day (user, 2026-10-13); resets 00:00 UTC.

## 2026-10-13 05:50 UTC: duration-matched word identity (analysis/pair_identity.py); CORRECTS line ~134
- Metric: pairwise discrimination of val token pairs with |d dur| <= 20 ms and |d next-onset gap| <= 30 ms (chance 0.5,
  prior-free). Known answers: oracle 1.000, duration-only 0.501. Sherlock dropped (same tokens for all runs).
- Isolated 1 s windows (MEG only): matched == unmatched for every model -> the MEG signal is NOT word length.
  A0 linear 0.58; base 5p 0.645-0.659; phoneme 0.68-0.69; long/hero last ckpt 0.69-0.70; iso-only training 0.63.
  The earlier claim "MEG decoding is essentially word-length decoding" was wrong.
- Sentence context: timing-only 0.855 on matched pairs (sentence rhythm identifies words); MEG models 0.88-0.90.
- Fusion timing + isolated MEG: matched pairs 0.866 -> 0.878 (independent-signal max ~0.888), BAcc@10 does not rise.
  => MEG evidence is real and largely independent of timing, but weak (d' ~0.7 vs timing ~1.6): it can add only
  ~+0.02 pairwise. To matter, isolated-word identity must rise to roughly 0.80 pairwise.
- Train vs val (analysis/pair_identity_local.py, isolated 1 s windows, duration-matched pairs, local CPU):
  train = Sherlock2 ses-1..3 (2638 tok), val_S = Sherlock1 ses-11 (1307), val_M = Moth 29 (1226). timing-only 0.49/0.50/0.52.
  base 5p 0.693/0.687/0.658; ph1 10p 0.749/0.726/0.680; long best 0.724/0.700/0.656; hero noaug last 0.763/0.729/0.673;
  hero aug last 0.759/0.724/0.656. => word-level MEG identity barely memorised (train-val_S gap 0.01-0.035); the large
  trainsub gap (0.88 vs 0.56 sentstart) lives in sentence context (memo_source: needs the segment's own MEG; zeroed/
  swapped MEG gap ~0.01) -> episodic recognition of training segments, not word code and not timing.

## 2026-10-13 09:36 UTC: IN FLIGHT (2 kernels, ~10 GPU-h of 12.45 left)
1. libribrain-local1s-long (configs/local1s_long.json): ViT1D local_win=1.0 -- each query sees only MEG
   [onset, onset+1 s], stem per window, onset-relative time, no other queries (check 10 in checks.py). Everything
   else identical to full4-long (60k steps, 5 h, plain CE, eval every 4k with per-step preds); select_set val_word.
   Hypothesis: without sentence context the model cannot memorise segments, so the word code keeps improving.
   Decide by (pre-registered): duration-matched pair score on val words vs full4-long at equal steps
   (0.691 @20k, 0.700 @40k, 0.696 end); train-vs-val_S pair gap (pair_identity_local.py) vs long base 0.024;
   and fusion with timing-only on val_sentstart top-10 vs 0.630. Falsified if pair score <= long base at equal
   steps and fusion does not beat timing alone.
2. libribrain-dascoli-ref (kaggle/dascoli_ref): organisers' d'Ascoli model, unmodified, default split
   (Sherlock1 1-10 train / 11 val / 12 test). Only infra change vs README: MAX_TRAIN_HOURS guard 10.5 -> 4.0.
   Compare on Sherlock1 ses-11 with the pair test (ours: base 0.687, ph1 10p 0.726, hero last 0.729).

## 2026-10-13 ~10:45 UTC: CORRECTION of all pair-test numbers above (05:50 and train-vs-val entries)
- BUG: saved/local widx index a FILTERED lb.data.Index (renumbered), not rows of index.npz; pair tests looked up
  duration/gap/unit at wrong rows (only 8-38% of labels matched) -> "matched" pairs were near-random pairs.
  Fix: Index.gidx (local scripts) and analysis/widx_global.to_global (saved Kaggle widx; self-test exact on 32449
  tokens). The old duration-only check was circular (same misaligned features); replaced by a strong per-word KDE
  decoder of (dur, next gap) fitted on train words: unmatched 0.729, matched 0.565 at 20/30 ms -> tolerance
  tightened to 5 ms / 8 ms, where it scores 0.500 [0.484, 0.519]. All numbers below at 5/8 ms, Sherlock dropped.
- Isolated 1 s windows, matched (unmatched): timing 0.511; A0 0.575 (0.584); base 5p 0.638-0.644 (0.643-0.660);
  ph1 0.670 (0.693); ph1 10p 0.661-0.677; long best 0.668, last 0.683 (0.701); hero noaug last 0.691 (0.706);
  hero aug last 0.683; iso-only 0.610. => MEG identity mostly NOT duration (drops only 0.01-0.025 when matched).
- Sentence context, matched: timing-only 0.816; MEG models 0.82-0.86.
- Fusion timing + isolated ph1 MEG on sentstart: 0.829 -> 0.840 (independence ceiling 0.854: partly redundant);
  BAcc@10 numbers unchanged (not affected by the bug).
- Train vs val (pair_identity_local.py, corrected): train / val_S / val_M: base 0.692/0.676/0.635; ph1 10p
  0.732/0.685/0.660; long best 0.710/0.672/0.635; hero noaug last 0.751/0.699/0.660; hero aug last
  0.748/0.685/0.651. Word-code train-val_S gap 0.016 (5p) growing to 0.05-0.06 (long runs), val_S still improving.
- Per checkpoint (pair_by_length.py): long base pair 0.598 @4k -> 0.683 end; hero noaug 0.647 -> 0.691; all
  duration thirds improve, longest third ~0.01-0.03 higher.
- Unaffected: all BAcc@10 tables, train/val BAcc gap tables, memo_source, fusion BAcc.

## 2026-10-13 19:30 UTC: RESULTS local1s-long + dascoli-ref (GPU used 5.40 + 1.82 h -> ~5.2 h left)
- d'Ascoli original (Sherlock1 1-10 train, 3.3 h; 3 s MEG from onset, no timing input; early stop ep 33, best 22,
  1.67 h train): val acc10 (47 cand, macro) 0.614, test 0.602.
  Same ses-11 tokens (analysis/dascoli_compare.py, n=1307): d'Ascoli 0.628 / pair 0.818; ours timing-only sentence
  0.638 / 0.813; base 5p sentence 0.681 / 0.861; ph1 10p sentence 0.696 / 0.865; ours isolated 1 s 0.32-0.38.
  FUSION (analysis/dascoli_fuse.py, w on half A, report half B): timing + d'Ascoli 0.646 -> 0.696;
  base 5p sentence + d'Ascoli 0.673 -> 0.730; ph1 10p + d'Ascoli 0.685 -> 0.694. Our own isolated MEG + timing:
  no gain on sentstart. => d'Ascoli extracts MEG information that is complementary to timing; ours mostly does not.
  Caveats: one session (in-domain Sherlock for d'Ascoli), one random half split, no weights saved (no holdout preds).
- local1s-long (pre-registered test): FALSIFIED. Pair score on val words peaks early (0.669 @8k vs long base
  0.615 @8k) then falls to 0.602 at the end (long base 0.683); train vs val_S pair at end 0.934 vs 0.604 (gap 0.33;
  best ckpt @8k 0.731 vs 0.692). Without context the model memorises the word windows themselves. Fusion with
  timing on sentstart: half B 0.600 vs 0.609 (no gain); full sentences +0.03.

## 2026-10-13 ~20:00 UTC: ensembles + compute
- Quota (kaggle quota): GPU 24.78 used / 5.22 left, TPU 0 / 20 left; both refresh 2026-10-17 (after deadline).
- Combos on ses-11 (analysis/combos.py, cache analysis/cache/ses11_mats.npz; 2-fold x20 cv gain, bootstrap sd ~0.015):
  base3 + ph3 + d'Ascoli 0.745 (alone 0.709, w 0.75); base3 + d'Ascoli 0.736 (alone 0.687, w 1.0); ph models gain
  little from d'Ascoli (+0.003 for ph3). Weights to be refit on holdout-like truncated windows.
- In progress: subagent extends kaggle/dascoli_ref with weight saving, inference path + known-answer check,
  ses-11 truncated exports, holdout scores. TPU probe kernel (kaggle/tpu_probe) queued.
- User: server probably up 2026-10-14 -> hero run there (our model train_all; possibly full-data d'Ascoli).

## 2026-10-13 19:47 UTC: PUSHED libribrain-dascoli-ref v2 (subagent-built; smoke passed incl. inference check, 960 holdout rows)
- Same training as v1 (default split, guard 4 h); adds best_state_dict.pt, inference-path known-answer check, ses-11
  exports full / sentstart-like (<=9-word chunks, end = last offset + 1 s) / isolated 1 s (with onsets), holdout
  scores [960, 50] (+ scores_its_contraction: choose "its" vs "it's" column on ses-11).
- New ensemble CSVs (not submitted; auto-mode blocked the upload, waiting for the user's OK):
  submissions/sub_base3ph3_shift0_t1.csv, sub_base3ph3_shift0.06_t1.csv (base x3 + ph1 x3 best.pt, tau 1).
- Final selection: up to 10 submissions count (user, Kaggle UI).
- 19:48 UTC SUBMITTED (user OK): sub_base3ph3_shift0_t1.csv public 0.638; sub_base3ph3_shift0.06_t1.csv public 0.644
  (best so far, ties timing-only 0.643). Today (UTC Oct 13): 8 of 10 used.

## 2026-10-13 21:30 UTC: d'Ascoli v2 results -> ensemble with d'Ascoli NOT useful in holdout format
- v2 (same recipe, new run): val 0.627, test 0.569 (v1: 0.614 / 0.602); inference check pass (trained model);
  best epoch 15, 1.33 h. Weights saved (kaggle_runs/dascoli-ref-v2/best_state_dict.pt); holdout scores saved.
- ses-11 d'Ascoli alone: full 3 s 0.626, holdout-like truncation (chunks <= 9 words, end = last offset + 1 s,
  mean 2.2 s avail) 0.492, isolated 1 s 0.247 (chance 0.213). "its" column >= "it's" column.
- Fusion (analysis/fit_dascoli_trunc.py, cv gain): FULL windows base3 +0.019, ph3 +0.026, base3+ph3 +0.001 (v1 had
  +0.049 / +0.003 / +0.036 -> v1 gains partly run luck); TRUNCATED: all gains <= 0 (-0.013..-0.003), w chosen 0.
  => no d'Ascoli ensemble for the holdout.

## 2026-10-14 20:20 UTC
- TPU v5e-8 WORKS via --accelerator TpuV5E8 (224 CPUs, 396 GB RAM, torch_xla 2.8 with 8 xla devices, jax 0.11).
  Tpu1VmV38 is not offered (probe sat queued). The v5e probe hung after the first step because my added jax.devices()
  call claimed the TPU before torch_xla -> burned 1.46 h; deleted. TPU left 18.5 h, GPU 3.72 h.
- rumo-server up: RTX 3080 10 GB, 12 cores, 30 GB RAM, 412 GB free; agent account, envs via uv.

## 2026-10-14 21:17 UTC: SERVER RUNS (user OK)
- Data on server: ~/libribrain2026/work/mm, 162 sessions 86.6 h (45 GB fp16); loader 25 batches/s.
- d'Ascoli all-sub0 (204 M params, 1 subject slot; val Sherlock1 ses-11 r2, test ses-12 r2; TRUNC_AUG off; guard 9 h):
  launched 21:13 via ~/dascoli/launch_real.sh (local copy kaggle/dascoli_ref/launch_real.sh); log
  ~/dascoli/out_all_sub0/run.log; outputs ~/dascoli/out_all_sub0/. ~1 h setup, ~21 min/epoch alone.
- Hero (configs/server_hero.json, train_all + include_test, no validation, last.pt): hero_base_s{0,1,2} 14k steps,
  hero_ph1_s{0,1,2} 20k steps (ph1), interleaved; launched 21:17 via ~/libribrain2026/launch_hero.sh; log
  ~/libribrain2026/runs/hero/log.txt. Smoke (configs/server_hero_smoke.json) passed incl. holdout.
- 21:44 UTC: hero_base_s0 done in 18.6 min (13.7 it/s on 3080; ~2.7x T4); hero_ph1_s0 running. All 6 ETA ~00:00 UTC.
- d'Ascoli all-sub0 FAILED at timeline loading: Word events with negative duration (e.g. -0.33 s) rejected by
  neuralset validation (Sherlock-only runs never hit them). Download (82 GB) done. Subagent fixing (drop dur<0 words,
  load-only check, launcher that allows GPU sharing); I relaunch.
- 22:00 UTC SUBMITTED (user: "holdout"): hero_base_s0 last.pt tau 0.75/0.5 no shift 0.594 (matched old base 0.618);
  tau 1 shift 60 ms 0.626 (old 6-model ensemble same recipe 0.644). Oct 14 UTC: 2 of 10 used.
- 21:48 UTC d'Ascoli all-sub0 RELAUNCHED (fix: drop 6 of 780,228 sub-0 words with negative duration; patch 3 in
  patches/apply_patches.py; run.py md5 9fb87885...). Shares GPU with hero (6.2 GB free at launch; OOM possible while
  both train -> relaunch after hero if so; caches kept). Log ~/dascoli/out_all_sub0/run.log.
- 21:55 UTC QUEUED (user OK): bigger model big_d768_l12 (d 768, depth 12, heads 12; else = base: 14k steps, lr 5e-4,
  bs 64, plain CE, val split, select val_sentstart tau 1, preds every 2k) via ~/libribrain2026/queue_big.sh (waits
  until no d'Ascoli run.py and no hero job; log runs/big/queue.log, output runs/big/). configs/server_big.json.
  Compare with base x3 (full2-k1/plain, full2-k2/plain_seed1, full3-k4/plain_seed2) on matched val + pair test.
- 21:59 UTC PUSHED libribrain-dascoli-trunc (kaggle/dascoli_trunc: dascoli_ref run.py with TRUNC_AUG default 1,
  guard 3 h; Sherlock setup, 500 slots) -> off-distribution test: v2 (no aug) scored 0.492 on cut ses-11 windows,
  0.626 full. If aug model ~0.6 on cut windows -> drop was off-distribution, not missing information.
- Hero at 22:00 UTC: base_s0 done, ph1_s0 82%; slowed 13.7 -> 9.9 it/s (d'Ascoli preprocessing on CPU). 6/6 ETA ~00:30.
- 22:40 UTC SUBMITTED (user OK): sub_hero3_shift0.06_t1.csv (hero base_s0 + ph1_s0 + base_s1, tau 1, shift 60) 0.599
  vs old 6-model same recipe 0.644. Oct 14 UTC: 3 of 10 used.
- 22:45 UTC KILLED hero job (user: "worthless"); finished: base_s0, ph1_s0, base_s1 (last.pt, fully annealed LR 6e-12).
  Old comparison models were mid-schedule: old base best = step 13.9k with LR 7e-5 (budget-cut, ~14% of peak);
  old ph1_10p best = step 20k of 30k, LR 1.25e-4 (~25%). Hero vs old was NOT checkpoint-matched.
  User idea: hero with a small validation slice for mid-checkpoint selection.
- d'Ascoli all-sub0 preprocessing 45/149 (~58 s each) -> GPU idle ~1.6 h before its training starts.

## 2026-10-15 00:12 UTC: OFF-DISTRIBUTION TEST (kaggle_runs/dascoli-trunc, TRUNC_AUG p 0.5): NOT off-distribution
- d'Ascoli trained with half its windows cut like the holdout: ses-11 full 0.615, cut sentstart 0.500 (no-aug run
  0.503), isolated 0.255 (0.242). Fusion with ours on cut windows: gain -0.005..-0.001 (analysis/fit_dascoli_trunc.py,
  DASCOLI_RUN=kaggle_runs/dascoli-trunc). => d'Ascoli's extra information is in MEG after the sentence end, absent
  in the holdout. d'Ascoli cannot help the holdout in either training mode.

## 2026-10-15 08:45 UTC: overnight server results
- d'Ascoli ALL-SUB0 (server, 204 M, 26 epochs, best ep 15): val (ses-11, 47 cand) 0.762; exports: full 0.778, cut
  sentstart 0.658, isolated 0.275. Outputs in server_runs/dascoli_all (best_state_dict.pt, holdout scores).
  Fusion (fit_dascoli_trunc.py DASCOLI_RUN=server_runs/dascoli_all): full windows +0.06..+0.11; CUT windows:
  timing +0.026, base3 +0.013, base3+ph3 +0.009 (w 0.75). By avail (fit_dascoli_avail.py): 1.0-1.5 s -0.017,
  1.5-2.0 +0.037, 2.0-2.5 +0.041, 2.5-3.0 -0.008. Isolated rows: d'Ascoli ~chance -> do not use there.
- big_d768_l12 (lr 5e-4, 14k steps): FAILED to learn MEG (val_word 0.19-0.21 = chance; sentstart 0.563 vs base
  0.665) -> optimisation failure (lr likely too high), not a capacity verdict.
- 08:41 UTC big_d768_l12_lr2e-4 launched on server (lr 2e-4, warmup 1000; configs/server_big_lr2e4.json; runs/big_lr2e4).
- 08:45 UTC SUBMITTED (user OK): sub_base3ph3_dasc075_shift0.06_t1.csv = old base3+ph3 best.pt, tau 1, shift 60,
  + all-data d'Ascoli (server_runs/dascoli_all/holdout_dascoli_scores.npz) w 0.75 sentence rows, 0 isolated
  -> public 0.654 (NEW BEST; same without d'Ascoli 0.644). Oct 15 UTC: 1 of 10 used.
- 09:00 UTC SUBMITTED (user OK): sub_base3ph3_dasc075_avail1.5_shift0.06_t1.csv 0.667 (NEW BEST; variant 2, validated
  +0.009 vs A on cut ses-11, analysis/ens_variants.py); sub_dascoli_all_alone.csv 0.578. Oct 15 UTC: 3 of 10 used.
- Research (subagent; copies in scratchpad/research): organisers' d'Ascoli team scored 0.731 on this LB (ours 0.578);
  paper Appendix B vocab-only utterances ("i think so", "we have time"); same-lab SimpleB2T: joint-sentence gain is
  largely timing shortcut, LLM prior helps; 2025 winners: seed ensembling, instance normalisation; cross-track
  holdout use banned. Final ranking = best public unless manually selected (organiser reply).
- 09:30 UTC big_d768_l12_lr2e-4 (lr 2e-4, warmup 1000, 14k steps, 52 min, 4.3 it/s): Sherlock-free val sentstart
  0.605 / sentence 0.571 / word 0.309 (base x3: 0.603-0.634 / 0.568-0.594 / 0.283-0.288); pair test word 0.660
  [0.643, 0.677] vs base 0.638-0.644; sentence ctx 0.847 (base 0.841-0.850). Small MEG gain (+0.02), single seed.
  lr 5e-4 version failed (chance). Outputs server_runs/big_lr2e4/.
- LM rescoring (analysis/lm_rescore.py, Qwen2.5-0.5B): proxy on server GPU (first attempt OOM next to big model);
  proxy baseline (MEG only) 0.652 on 300 in-vocab transcript runs; beta results pending (runs/lm/proxy.log).
- 09:50 UTC LM proxy (300 transcript fragments, 1012 words): MEG only 0.652; beta 0.25 0.636, 0.5 0.604, 1.0 0.548
  -> raw LM prior HURTS (re-introduces word frequency under a balanced metric; fragments unlike holdout utterances).
  Next: frequency-debiased (PMI-style) LM term.
- Big model stats (Sherlock-free val): word +0.024 (paired bootstrap SD 0.011; base seed SD 0.002); sentstart -0.011 (0.016).
- 09:57 UTC launched big_d768_l12_lr2e-4_30k on server (30k steps ~10 passes, lr 2e-4, eval every 2k with preds;
  configs/server_big_long.json, runs/big_long) to find where val loss turns. 14k run: sentstart val loss still at
  minimum at end (4.017 < base 4.022/4.033), train-val gap 0.13 vs base 0.08.
- LM holdout rescoring done (server): submissions/sub_v2_lm0.1_debias.csv, sub_v2_lm0.2_debias.csv (from the 0.667
  file; sentence rows only; top-10 overlap with input 9.2 / 8.5 of 10). Not submitted yet.
- 10:10 UTC LM proxy moved to Kaggle T4 (kaggle/lm_proxy, slug libribrain-lm-proxy; inputs analysis/cache/proxy600_ens6.npz =
  600 transcript fragments with 6-model ensemble val rows, MEG-only 0.605; betas 0.05-0.2, debias on/off). Server
  proxy killed so big_long (30k) has the GPU. Deadline 2026-10-16 12:00 UTC; Oct 15 UTC 4 of 10 submissions used.
- 10:27 UTC SUBMITTED (user OK): sub_v2_lm0.1_debias.csv 0.652 (input file 0.667; -0.015 within LB noise ~0.033).
  Kaggle proxy (600 fragments, ens6 rows): MEG 0.605; beta 0.05/0.1/0.15/0.2: 0.611/0.617/0.628/0.617 (no debias),
  0.606/0.616/0.615/0.614 (debias). Proposed decisive LB probe at large beta (0.5). Oct 15 UTC: 5 of 10 used.
- 10:45 UTC SUBMITTED (user OK): sub_v2_lm0.5_debias.csv (Kaggle kernel libribrain-lm-holdout) 0.676 NEW BEST
  (input 0.667; beta 0.1 0.652). Proxy predicted -0.07..-0.10 at beta 0.5 -> holdout sentences far more LM-friendly
  than transcript fragments. Top-10 overlap with input 7.0/10 on sentence rows. Oct 15 UTC: 6 of 10 used.
- 10:41 UTC Kaggle: libribrain-lm-holdout v2 = beta 1.0 (narrow search B16 K12 top5) -> submit when done (user OK);
  libribrain-lm-wide = beta 0.5, all 50 words per position, beam 64, top 20 (matched to the 0.676 file except width).
  analysis/lm_rescore.py now takes --beam --cand --top.
- 10:50 UTC SUBMITTED (user OK): sub_v2_lm1.0_debias.csv 0.635. LM beta curve on public LB (narrow search, debias,
  input 0.667): 0.1 -> 0.652, 0.5 -> 0.676, 1.0 -> 0.635; all within noise; no large gain at any beta; beta 1.0 starts
  overriding MEG (top-10 overlap 5.8/10). Oct 15 UTC: 7 of 10 used.
- 11:05 UTC SUBMITTED (user OK): sub_v2_lm0.5_debias_wide.csv (Kaggle libribrain-lm-wide: beta 0.5, debias, all 50 words,
  beam 64, top 20) 0.688 NEW BEST. Chain: 0.667 (input) -> 0.676 (narrow) -> 0.688 (wide). Oct 15 UTC: 8 of 10 used.
  Final-selection candidates: 0.688, 0.676, 0.667, 0.654, 0.644, timing-only 0.643.
- 11:50 UTC big_long (30k, lr 2e-4): val loss min at 10k (3.5 passes; 4.088 sentstart); sentstart best 0.624 @6k, falls
  to 0.576; isolated words rise to ~0.39 @8 passes; train-val gap +0.11 -> +0.30 (memorisation). No checkpoint beats the
  14k fully-annealed run (0.645 / 0.356). Fold split built: lb/folds.py, data/index/folds_top200.npz (1817 units,
  917/900, 8791 words, 4425 scored; texts repeated >20x dropped), hooked into kernel_main via cfg fold_file/fold.

## 2026-10-15 ~12:00 UTC: FINAL EVALUATION = THEIR RUN OF OUR CODE (read whole libribrain.com site repo)
- Blog "Competition Leaderboard Announcement" (2026-09-11): "all final rankings will be based on code-reviewed
  submissions"; teams must flag "any discrepancy between a score currently shown on the public leaderboard and the
  result we should expect when we run your submitted code". FAQ: final rankings on "independent holdout data ...
  recorded with stimuli entirely different from anything released". Verification: runnable checkpoints (+ training
  code on request). No runtime/compute/hardware limit stated (2025 or 2026). Cross-track leakage banned in evaluated code.
- Implications: deliver ONE reproducible pipeline (checkpoints -> 6-model ensemble -> d'Ascoli fusion (>=1.5 s rule)
  -> LM rescoring) runnable in ~1 GPU-hour; avoid holdout-specific tuning (the 60 ms onset shift was derived from the
  released holdout -> drop or document as a general correction); Kaggle CSV selection likely secondary.
- 12:25 UTC FOLDS: configs/server_fold{0,1}.json (per fold: base s0 18k-schedule stop 14k, ph1 s0 30k-schedule stop 22k,
  base s1; best.pt by val_sentstart incl. fold units). Two folds in parallel thrashed the disk (iowait 49%, 0.3 it/s) ->
  fold1 killed, fold0 alone at 13.9 it/s (~13:35 UTC); fold1 auto-starts after via ~/libribrain2026/queue_fold1.sh
  (~14:50 UTC). Fold leak check (analysis/check_folds.py): 0 of ~29k crops overlap fold units, both folds. PASSED.
  LESSON: never run two training jobs on the server at once (45 GB data vs 30 GB RAM).
- Ensemble scaling (analysis/ens_scaling.py, Sherlock-free val): 1->4 models +0.027, flat after; submitted 6 = 0.653;
  + big model 14k: +0.000; + big 30k: -0.017. No more seeds / no big model in the final ensemble.

## 2026-10-15 ~13:00 UTC: HOLDOUT IS (MOSTLY) NATURAL SPEECH, NOT VOCAB-ONLY SENTENCES (analysis/moses_check.py)
- Rules/pnpl docs: every heard word is a row; primary metric = balanced top-10 over the 50 competition words; not stated
  whether rows can have other true words. Data (6-model ensemble, full 2001-way outputs):
  top-1 non-competition: val competition rows 0.117, val Moses-only rows 0.415, val other rows 0.759, HOLDOUT 0.613;
  top-1 '<rare>': val competition 0.07, val non-competition 0.66, HOLDOUT 0.52; holdout confidence not lower than val.
  -> roughly 3/4 of holdout rows are words outside the 50 (mostly rare/content words, not Moses words).
- The earlier assumption "holdout sentences consist only of vocabulary words" was never verified and is WRONG.
  The 50-word LM search forced most positions into competition words (corrupt context) -> explains weak LM gains.
- Our ordinary natural validation sentences match the holdout type; the vocab-only fold re-split loses its purpose
  (fold models still useful as extra seeds). Next: open-vocabulary LM rescoring (candidates from full 2001-way head
  + rare option), tuned on ordinary validation.
- 13:30 UTC MASKED-LM rescoring (analysis/mlm_rescore.py, bert-large-uncased; context = neighbours' top-1 if known and
  conf >= theta else [MASK]) on NATURAL validation (ses-11 + Moth 29, 2534 scored rows, base 0.688): every setting
  <= 0 (best theta 0.3 beta 0.1 debias: -0.001 +- 0.006; larger beta much worse). => LM context from MEG-decoded
  neighbours does not help on natural sentences; Qwen 50-word holdout gains (0.676/0.688 vs 0.667) most likely noise.
  Final code: no LM; ensemble + d'Ascoli (>=1.5 s rule); onset shift open.
- 13:16 UTC sampled-neighbour masked-LM (S=8, top-20 posterior, rare -> [MASK]): all beta <= 0 (best -0.009 +- 0.005).
  Consistent with SimpleB2T (organisers' lab): joint decoders (timing shortcut) give little benefit from LLM priors;
  their gains come from isolated decoding + repeated observations + constrained domain. LB noise re-estimated: if ~1/4
  of sentence rows are scored, public SD ~0.06 per score (~0.04 for related pairs) -> LB comparisons uninformative.

## 2026-10-15 ~13:45 UTC: SCORING INVESTIGATION (subagent; files scratchpad/scoring/) -- REVISES 13:00 entry
- Organiser on Kaggle forum (topic 748465, 2026-10-12): "We'll evaluate your best submission on the public score by
  default, unless you manually select a different one on the Submissions tab"; "choose 10" wording left in by accident.
  Rules 7a: winners by Private Leaderboard; code reviewed/re-run afterwards (leakage check); no re-run on new data stated.
  -> SELECT THE FINAL SUBMISSION MANUALLY.
- Organiser feed (kaggle-harvester .../pnpl-competition-2026-deep.json) exact BAcc@1 fractions of 93 teams: LCM of
  denominators = 50 x lcm(1..12) -> every word has <= ~12 scored trials in the scored (public) part, incl. 7, 9, 11.
  Incompatible with natural speech (frequent words would have dozens) -> constructed holdout with ~balanced word counts,
  most rows probably competition words (960/50 ~ 19 per word).
- => The 13:00 inference "3/4 of rows are other words" is very likely WRONG. New hypothesis for the 52% '<rare>' top-1
  rate on holdout: speaking-style/rate shift (holdout median inter-onset 0.21 s vs ~0.14 s after competition words in
  val). The 50-word LM rescoring may be the right model after all (natural-sentence MLM validation was the wrong test).
- 13:55 UTC speech-rate check: holdout inter-onset median 0.210 s (IQR 0.14-0.34), 4.0 words/s == natural training
  sentences (0.220, 0.14-0.35, 3.85 w/s), NOT competition-word-only sentences (0.180, 5.3 w/s). => holdout = natural
  sentences, probably SELECTED for balanced competition-word counts (<= ~12 per word public); other words unscored.
  Retract "LM rehabilitated". Recommended final selection: sub_base3ph3_dasc075_avail1.5_shift0.06_t1.csv (0.667;
  validated components only). Must be selected manually on Kaggle (else best public 0.688 = unvalidated LM file).
- 14:00 UTC USER: organiser confirms holdout words are ONLY the 50 competition words. => retract natural-speech /
  3-in-4-OOV inferences. '<rare>' top-1 on holdout = distribution shift: holdout spoken at natural rate (4.0 w/s) vs
  competition-word-only training sentences (5.3 w/s) -> longer/spaced competition words read as content words.
  50-word LM rescoring is the right model; fold vocab-only validation is the right test. Plan: (1) exact table-based
  Qwen decoding (3-word context, 50 words) + n-best full-Qwen rescoring; (2) tune on fold held-out sentences;
  (3) speech-rate test-time compression check ('<rare>' share).
- 15:25 UTC CORRECTION (user): the organiser said the OPPOSITE: holdout = natural sentences, every heard word a row,
  only the 50 competition words scored. => 13:00 entry stands; the 14:00 entry is void. Both folds finished
  (fold0: base_s0 0.668, ph1_s0 0.661, base_s1 0.671; fold1: 0.667, 0.671, 0.687 best val_sentstart). Note: earlier
  STATUS timestamps today after ~11:00 may be ~1-2 h early (clock misread).
- 15:50 UTC DIRECT TEST of the submitted LM method on NATURAL validation (lm_rescore.py valfile, analysis/cache/
  natval_ens6_50.npz; 943 chunks, 2534 scored rows, base 0.688): beta 0.1 -> 0.672 (-0.016 +- 0.011);
  beta 0.5 -> 0.558 (-0.130 +- 0.017). => LM files (public 0.652/0.676/0.688/0.635) were LB noise and would score
  far worse in private. FINAL SELECTION (manual, Kaggle Submissions tab): sub_base3ph3_dasc075_avail1.5_shift0.06_t1.csv.
- 16:41 UTC launched configs/server_aux51.json on server (runs/aux51): aux51_w1_s0 (CE_V + 1.0 x CE_51) then
  control_w0_s0, both seed 0, 30k schedule, eval every 2k, best.pt + early stop (patience 3) on validation LOSS
  (new cfg keys select_on_loss, early_stop_patience in lb/train.py; smoke-tested). Note: val_loss of the aux arm
  includes the CE_51 term (selection within-run only). Earlier control: a4b0 (weight 4) 0.614/0.542/0.277 vs base
  0.609-0.634/0.568-0.594/0.283-0.285 (Sherlock-free sentstart/sentence/word); head51-only 0.488.
- 16:50 UTC queued configs/server_wsd.json (runs/wsd, via ~/libribrain2026/queue_wsd.sh, starts when no kernel_main
  runs): wsd_base_s0 = base, constant LR after warmup, plateau (3 evals w/o val-loss improvement) -> linear cooldown
  over 3000 steps, no step cap (user: if it never plateaus, let it run). New cfg plateau_cooldown_steps in
  lb/train.py (smoke-tested: plateau @75, cooldown to 0, stop @96).
- 17:00 UTC export of pooled val+test predictions running on server (analysis/export_preds.py -> runs/export/
  valtest_ens6.npz, valtest_iso.npz; 3615 chunks, 21842 rows, 7774 scored). Then analysis/combo_pooled.py (J+I+D+C).
  User: test all promising things; 10 final selections -> variance strategy: make the validated file the highest-public
  among selected (safe if only 1 counts); fill other slots with diverse, validation-equal variants (members, tau,
  d'Ascoli weight, onset shift); never select LM beta>=0.5 files (validated -0.13).
- 17:07 UTC combo_iso_lm.py (local natural val, 2534 scored): alone J 0.688, I 0.357, D 0.538, C (LM context) 0.396;
  CV: J 0.685, J+I 0.681 (wI 0), J+I+D 0.686 (wD .25), J+I+D+C 0.685 (beta 0); LM increment -0.001 +- 0.009.
  => everything (isolated MEG, word length, LM context) redundant with the joint ensemble. Pooled val+test pending.
- 17:16 UTC POOLED val+test combo (7774 scored; runs/export/combo_pooled.log on server): J 0.678 (val 0.669, test
  0.697); +I +0.000 (wI 0); +D +0.003 (sd .005); +C (LM) -0.001 (sd .003). => LM direction closed (5 tests agree);
  no LM-aware training. Next: rank candidate ensembles on pooled set (per-model export of 13 models running).
- 17:55 UTC ensemble ranking on pooled val+test (analysis/rank_ensembles.py; 7774 scored): submitted old6 tau1 0.678
  = best validated. old6+big 0.680 (+0.001 +- .002), all12+big 0.678, all12 0.674, old ph3 0.673, tau .75 0.675,
  fold6 0.667 (-0.011), tau 1.25 0.659, base-only 0.655. Greedy-on-val selection: test 0.693 < old6 test 0.699.
- 20:05 UTC aux51 pair + WSD done (server_runs/aux51, server_runs/wsd). Sherlock-free sentstart/sentence/word:
  control (cosine 30k, early stop on val loss, best 12k) 0.605/0.558/0.282; aux51 w1 (best 30k: its val loss incl.
  CE51 never plateaued) 0.598/0.576/0.300 -> no clear effect; WSD (plateau only at 24k = 8.5 passes; best val loss
  4.177 vs fixed 14k schedule 4.02) 0.582/0.573/0.329 -> no gain. Fixed 14k schedule stays the best recipe.
- 20:05 UTC contextual-embedding aux (Option A) implemented: build_index writes words.npy; analysis/ctx_embed.py (BERT-base
  layer 8, mean sub-words, PCA 256, index verified row by row); cfg emb_aux/emb_file in train.py (cosine loss on query
  outputs); smoke-tested locally. Server: embeddings computing (runs/emb/embed.log) -> queue_emb.sh starts
  configs/server_emb.json (emb1_s0 = control_w0_s0 settings + emb_aux 1.0).
- 20:30 UTC error analysis (analysis/error_analysis.py, pooled 7774): first word of chunk 0.562 vs middle 0.680, last
  0.621; long gap to next onset (>0.3 s) 0.39-0.46; worst words has/that/think/it/have/had/all/at (not frequency-
  driven); confusions the<->a<->an, and->but, in<->on; misses median rank 19 (35% at 11-15).
- Per-word offsets (analysis/word_offsets.py): in-sample +0.035, CV held-out -0.006 +- 0.004 -> overfits; keep tau 1.
- 20:15 UTC long-gap analysis (analysis/gap_analysis.py): model reads long gap as long word (top-1 people/always/really/
  new/it's after gaps >0.15 s, true often and/was/all/that + pause); gap-only term D does not help (CV -0.001, per-bin
  too). Phoneme models better on gaps >=0.15 s (+0.02..+0.04) -> silence/offset supervision helps. Implemented dur_aux
  (Huber regression of log duration + log pause after word on query outputs; cfg dur_aux), smoke-tested; queued
  configs/server_dur.json (dur1_s0 = control settings + dur_aux 1.0) after the emb run (queue_dur.sh).
- 20:45 UTC added crop mode 'end' (unit's last k words; lb/data.py, verified: last query = unit's last word, jitter 0 ->
  crop starts exactly at first onset). Queued configs/server_hmatch.json (hmatch_s0 = control settings + crop_jitter 0
  + mix single .2/start .4/end .3/mid .1) after emb and dur runs (queue_hmatch.sh). Evaluate first/last/all words.
- Pause detector (analysis/pause_detector.py, ph head class 0): frame AUC 0.939, word pause>=0.1s AUC 0.957; but real
  pauses only in gaps >0.3 s (19% of those; 3% of scored rows) -> 0.15-0.3 s errors are lengthened short words.
  ph vs base (analysis/ph_vs_base.py): +0.018 (z 2.4); gains at gaps 0.15-0.2 (+0.039), middle words, TIMIT;
  none on first words/Sherlock/Moth. Mixed ensemble >= phoneme-only (ph5 -0.003); keep base3+ph3.
- 20:25 UTC per-word significance (analysis/per_word_sig.py, pooled 7774): hardest that .37 [.30,.44], it .47, had .48,
  at .50 (well-sampled, real); ph vs base significant (BH q<.1) 8/50: ph better but/all/this/so/he/and/the, ph WORSE
  were (-0.19, z -3.7) -> keep mixed ensemble.
- Added crop mode 'whole' (entire unit, no slicing) + cfg max_crop_s (training crop cap; 26% of train units > 6 s cap,
  holding 52% of train words). Queued configs/server_whole.json (whole_s0: mix whole 1.0, crop_jitter 0, max_crop_s 20,
  else control settings) after hmatch (queue_whole.sh). Server queue: emb1_s0 (running) -> dur1_s0 -> hmatch_s0 -> whole_s0.
- 20:45 UTC big model on pooled val+test: 0.644 vs base seeds 0.651/0.631/0.632 (seed spread 0.02!) -> within seed noise.
  Single-seed comparisons cannot resolve +-0.02; need >= 2 seeds per arm.
- Per-word base/phoneme mixing (analysis/per_word_mix.py, CV): free -0.005 (overfits), constrained +0.0005 -> no.
- 20:50 UTC queued configs/server_ph2x.json (runs/ph2x, after whole_s0): ph_base_s0, ph_2x_s0 (d512 depth10 heads8 lr 3e-4
  warmup 800), ph_base_s1, ph_2x_s1; all phoneme_aux 1.0, control schedule + val-loss selection/early stop.
- 20:40 UTC emb1_s0 (contextual BERT-embedding aux, weight 1) vs control_w0_s0, Sherlock-free val: val loss 4.111 vs 4.162;
  sentstart .617 vs .605, sentence .584 vs .558, ISOLATED WORDS .343 vs .282 (+0.061; base seed spread there .283-.288).
  Promising. Pooled export running (runs/export/valtest_emb_ctrl*.npz); second seed to queue.
- 20:55 UTC REORDERED server queue (user OK): old waiters stopped; ~/libribrain2026/master_queue.sh runs, after dur1_s0:
  emb2 (emb1_s1, emb_ph1_s0 = emb + phoneme) -> hmatch -> whole -> ph2x, strictly sequential (log runs/master_queue.log).
- 21:05 UTC per-word metrics: log-prob of true word ~1.6x more precise than top-10 hits (median |z| 1.58 vs 0.99;
  22 vs 12 words |z|>2), but per-word mixing chosen by log-prob -0.010 (shrunk -0.003); by AUC with level-free mixing
  (analysis/per_word_auc.py) -0.004 (shrunk -0.002). => no per-word ensemble rule beats plain averaging; closed.
- 21:10 UTC POOLED single models (sentence rows, 7774): base s0 .651, s1 .631, s2 .632, ph1 10p .639, EMB .636,
  control_w0_s0 .615 (weakest of all!), aux51 .639, wsd .634. EMB vs control +0.021 (z 2.3) but control is an unlucky draw;
  EMB vs base seeds -0.015/+0.005/+0.004 -> within seed spread. Possible real gain only on isolated words (Sherlock-free
  word set .343 vs base .283-.288). Judge emb1_s1 / emb_ph1_s0 against ALL comparable single models.
- 21:20 UTC model x word "luck" (analysis/model_word_luck.py, pooled, chunk split-halves): per-model per-word AUC
  advantages REPLICATE (split-half r = +0.51; top-10% advantages r = +0.75) but best-on-A specialist < ensemble on B
  (-0.006 AUC; top-10 -0.011). Per-word WEIGHTED ensemble over ALL 17 models (softmax(k * advantage_A), level-free):
  k=50 +0.009 (sd .003), k=100 +0.0095 (sd .002) held-out top-10 vs submitted 6; over 6 models only ~0. CANDIDATE.
- 21:45 UTC analysis/word_luck_sides.py (20 random chunk halvings + val<->test transfer): random halves both k50 +0.008,
  pos-only k100 +0.008, neg-only ~0 -> the gain is the boost side, not muting. BUT tune on val / score on test: +0.000 / -0.001
  (k50), test->val -0.001 / -0.011 (k100). Gain does NOT transfer across splits (random halves share sessions/texts).
  Per-word weighting REJECTED for the holdout (new session).
- 22:00 UTC analysis/global_weights.py (one weight per model, fit on val -> score test and reverse), vs submitted 6:
  eq17 -0.006/-0.005; NLL-optimal convex weights -0.010/+0.001; Caruana greedy -0.000/+0.006. Per-model temperature
  calibration: fitted T 0.95-1.19 (scales already ~equal), eq17 calibrated -0.003/-0.005. The extra 11 models are ~0.01
  weaker singles (fold models with less data, single-seed variants); diversity plateaus at ~4 models -> keep submitted 6.
- 22:40 UTC user: per-model word strengths on TRAINING data (more rows). Kaggle kernel rumoschilling/libribrain-train-export
  (kaggle/train_export/, dataset rumoschilling/libribrain-ckpt17 = the 17 checkpoints m00..m16, names in scratch
  names17.txt = valtest_all13 order + emb_ctrl order): 8 random Sherlock train sessions (44.9k words), holdout-style
  sentence chunks -> train_per50.npz. Test: do train-measured strengths predict val+test strengths / weighting gains?

## NIGHT PLAN (user away 2026-10-15 ~21:10 UTC -> ~07:00 UTC; deadline 2026-10-16 12:00 UTC; NO submission without user OK)
Server: master_queue.sh (emb2 -> hmatch -> whole -> ph2x, ~30-40 min per run, early stopping) then queue2.sh
(~/libribrain2026/queue2.sh, log runs/queue2.log): pops lines of queue2.txt (config path, or 'CMD <shell>'); if empty
runs FILL runs = more seeds of the phoneme control recipe (runs/fill/ph_fill_sN, N from 10) so the GPU never idles.
Stop: touch ~/libribrain2026/queue2.stop at ~09:15 UTC (last run must finish before ~10:00 to be exported/ensembled).
Each wake-up (cron ~every 30 min):
 1. server alive? master_queue.log / queue2.log / nvidia-smi; GPU idle > 5 min without a reason -> fix.
 2. newly finished runs (RUN_OK in runs/*/log.txt): export pooled val+test per-model preds on the server
    (analysis/export_preds.py, PER_MODEL=1; short inference job, may overlap training), fetch, compare with all
    comparable single models (base vs base variants, phoneme vs phoneme), val and test separately + pooled.
 3. WINNER rule: variant mean over its seeds >= +0.010 pooled over the matched control singles, same sign on val AND
    test -> put 2-3 more seeds of it at the TOP of queue2.txt (ensemble of a better recipe needs >= 3-4 members).
 4. Kaggle train-strength result (libribrain-train-export): if train-measured strengths transfer (r >= 0.3 AND
    train-fitted weighting >= +0.005 on val+test) -> queue a 'CMD' inference job scoring many more train sessions.
 5. Morning: build candidate ensembles (submitted 6 + winners / fills) on pooled val+test, holdout CSVs with the 0.667
    recipe (d'Ascoli 0.75 on >=1.5 s rows, 60 ms shift, tau 1); propose to user; user selects/approves submissions.
Server autonomy (no dependence on this session): ~/libribrain2026/autoexport.sh exports every finished run (RUN_OK) to
runs/export/auto/<name>.npz + _per50.npz (pooled val+test, same row order as valtest_all13). If the Claude session
died: resume with `claude --continue`, recreate the cron wake-up, fetch runs/export/auto/*, continue the plan.
- 21:20 UTC train-export result (analysis/train_strengths.py; Kaggle 7 min, 18,023 scored train rows, fold units dropped):
  memorisation gap train vs val+test 0.06-0.12 per model (submitted 6: 0.763 vs 0.678; wsd 0.758/0.634 largest).
  Per-word AUC advantages train vs val+test r = +0.13 (top-10%: +0.28) vs +0.51 split-half within val+test.
  Train-fitted per-word weights on val+test: pool all k20 +0.002, k50 +0.005, k100 -0.004 (not monotone, noise);
  Caruana on train picks the most-memorising model (wsd .38) -> -0.002. Rule (r >= 0.3 and >= +0.005 robust) NOT met:
  train-measured strengths are mostly memorisation. Not scaling up. Per-model/per-word weighting closed.
- 21:35 UTC user: score ALL training data anyway (cheap: forward passes only). Kaggle kernel
  rumoschilling/libribrain-train-export-all (kaggle/train_export/export_all.py, streaming 8-session batches, budget 55 min,
  150 remaining sub-0 sessions with train units, random order in sessions_all.json) -> sess/<sid>.npz. Sessions not done
  in budget -> run export_all.py on the server (LB_MODE=server) as a 'CMD' line in queue2.txt.
- User: how much does training on less data hurt (cost of cross-fitting)? No clean data so far (fold models lose ~1%).
  Queued FIRST in queue2.txt: configs/server_frac75.json = phoneme control recipe without 28 of 112 Sherlock train
  sessions (configs/frac75_heldout.json, ~75-80% of words), run ph_frac75_s0 (starts after master queue, ~03:00 UTC).
  Compare pooled val+test with ph_base_s0/s1 + fills; also its out-of-sample predictions on the 28 held-out sessions.
- 21:20 UTC wake: dur1_s0 (dur_aux 1, control settings) pooled 0.6488 (val .6345 / test .6720), first-word .545 (best
  of all), last-word .528 (worse); vs control-settings singles (control .615, aux51 .639, wsd .634, emb1 .636; mean
  .631): +0.018, above on val AND test; adding it to the submitted 6: +0.0050 (largest of any single). WINNER rule met
  (1 seed) -> configs/server_dur2.json (dur1_s1, dur1_s2) at TOP of queue2.txt (before frac75).
  New: analysis/eval_new.py (scores fetched runs/export/auto/*_per50.npz vs the 17 refs, + 6+model gain).
- 21:30 UTC analysis/spec_transfer.py (user: specialists real, more held-out data would reveal them?): reliability of
  per-model word specialisation within val .63, within test .54; val vs test r = +0.22, noise-corrected (true) +0.38
  -> only ~40% of a seed's specialisation is shared across sessions. Expected val->test r with 2x/4x/10x more held-out
  rows: .28/.32/.36 (ceiling .38). Oracle (weights fitted AND scored on test, optimistic): +0.009 (k50), +0.012 (k100).
  Realisable gain from more held-out data is a fraction of that (< ~+0.004) and costs training data for every member.
- 21:40 UTC analysis/where_gain.py dur1_s0 (row hit rates vs 4 control-settings singles; vs all 17 similar):
  all +0.018 (z 5.3); by word DURATION: <0.15 s +0.006 (z 1.4, 61% of rows), .15-.25 s +0.036 (z 5.3), >=.25 s +0.039
  (z 2.7); middle words +0.022 (z 5.1), first +0.011, last +0.008 (both n.s.); corpus TIMIT +0.025, TheMoth +0.025,
  Sherlock1 +0.008, MOCHA +0.007. Words: very/were/this/at/that/there/not up; do/for/they/people down.
  -> the aux does what it was meant to: better encoding of word length for longer words. Single seed; s1/s2 queued.
- 21:55 UTC analysis/exploit_dur.py (few-parameter ways to use the dur specialist, fit val->score test and reverse):
  plain 6+dur equal weights (w=1/7): +0.0045 / +0.0059 (both directions). Fitted global w: +0.0017/+0.0017; long-word
  column group (33 of 50 words >= .15 s): fits the SAME weight for both groups (+0.0017); row gating by inter-onset
  interval (bins .25/.4 and tertiles .11/.16): +0.0027/-0.0035 and +0.0018/+0.0021. -> nothing beats plain inclusion;
  the specialty is in ROWS (true word long), which the column/IOI gates cannot isolate; averaging already uses it.
  Exploit = more dur seeds as ensemble members (s1, s2 queued); final candidates: 6 + dur seeds, equal weights.
- 22:05 UTC REORDER (user: the dur seeds decide whether a dur ensemble simply beats the old one): master_queue.sh
  killed during emb2 (emb2 keeps running). queue2.txt now: dur2 (s1,s2) -> dur3 (s3) -> hmatch -> whole -> durph ->
  ph2x -> frac75 -> fills. Est.: emb2 done ~22:20, dur s1-s3 ~00:10, hmatch/whole ~01:30, durph ~02:05, ph2x ~05:00,
  frac75 ~05:35. Morning comparison: dur4 ensemble vs submitted 6 vs 6+dur4 (pooled, val, test separately).
- 22:15 UTC REORDER per user (frac75 first): queue2.txt = frac75 (ph_frac75_s0, s1; phoneme control recipe without 28
  of 112 Sherlock train sessions) -> phbase (ph_base_s0, s1 = SAME recipe, full data = matched controls) -> CMD
  analysis/export_all.py LB_MODE=server on the 28 held-out sessions with 21 models (17 + 2 frac75 + 2 ph_base) ->
  runs/export/frac75_heldout/sess -> dur2 -> dur3 -> hmatch -> whole -> durph -> ph2x_big (ph_2x_s0, s1).
  USER RULE: split more aggressively (5-10% extra held out) in future runs ONLY IF frac75 is not worse than the
  full-data controls (pooled val+test), AND held-out specialisation predicts val+test specialisation. Resolution with
  2 vs 2 seeds: SE of the difference ~0.01 (seed SD ~0.01) -> "not worse" is only testable to about +-0.015.
  ETA: frac75 ~23:30, phbase ~00:40, held-out scoring ~00:50, dur s1-s3 ~02:35.
- 22:45 UTC user: weight formula not principled -> analysis/stack_ml.py = regularised ML stacking, convex fit:
  per word c, weights W[:, c] = softmax(theta[:, c]) over models (simplex: pure weighting), theta minimises
  CLASS-BALANCED NLL + lam*|theta|^2 (shrink to equal), lam by 2-fold CV inside the fitting split. (First version
  without simplex/balance: NLL 2.90 -> 2.53 but top-10 -0.06: per-word rescaling = frequency shift; fixed.)
  Results vs submitted 6 (val->test / test->val): pool 17 per-word -0.0067 / -0.0124, global -0.0052 / +0.0091;
  pool 6 per-word -0.0059 / -0.0041, global -0.0042 / -0.0043. Held-out NLL improves only ~0.01. -> with the
  principled formula too, no transferable gain on current data (consistent with true cross-session r ~0.38).
- carveout_opt.py: user+agent cap f <= 0.15; decision = smallest f within 80% of best allowed net, net >= +0.005,
  else f = 0. Self-test (in-sample Kaggle data, meaningless numbers) runs end to end.
- 23:05 UTC REORDER per user (more validation for hypothesis tests): hmatch/whole/durph/2x now trained on the frac75
  split ON TOP OF the phoneme recipe (configs/server_f75_{durph,hmatch,whole,ph2x}.json; controls = ph_frac75_s0/s1),
  judged on the 28 held-out sessions (63k scored rows) + val+test. dur s1-s3 stay full-data (final members).
  queue2: frac75 -> phbase -> CMD score 21 on held-out -> dur2 -> dur3 -> f75_durph -> f75_hmatch -> f75_whole ->
  f75_ph2x -> CMD score 25 on held-out (runs/export/frac75_heldout25).
- 23:10 UTC analysis/spec_gated.py (user: weight only specialists far above noise): per-pair bootstrap SE, z = I/SE.
  Significant specialists are REAL (|z|>3: 50 on val vs 2.3 by chance; |z|>4: 16 vs 0.1) but gated weighting
  (boost x2/x0.5, soft-threshold softmax, ML stacking free only for |z|>Z) on the other split: -0.013..+0.005, no
  consistent sign. Why: of the |z|>4 specialists, 70-81% keep their sign on the other split but their advantage
  shrinks to 26-29% (|z|>3: 10-27%) -> e.g. base_s2/will +0.084 -> -0.030; emb1/do +0.067 -> +0.052 (rare stable one).
  Specialisation exists but is mostly session-bound; after shrinkage too small to move macro top-10.
- 23:35 UTC analysis/eb_lda.py (user: make the weighting optimally noise-robust): per word, Fisher discriminant
  w ~ Sigma^-1 delta (Ledoit-Wolf Sigma) or diagonal d'/sd, with EMPIRICAL-BAYES shrinkage of each model's separation:
  dev * tau2/(tau2 + sigU2 + SE2[m,c]); tau2 = cross-SESSION covariance inside the fitting split, SE2 per pair by
  bootstrap; columns keep the equal-weight column's level AND spread (top-10 compares columns). No tuned constants.
  (v1 bug: per-word pooled SD -> model temperature looked like transferable specialisation; fixed to per-model d'.)
  Estimated kappa (fraction kept): val-fit median .54 (17 models) / .65 (6); test-fit .38 / .32 (direct val<->test
  persistence ~.25). vs submitted 6, val->test / test->val: pool 17: diag EB -0.0002 / -0.0054 (equal pool -.0059 /
  -.0050), LDA EB -0.010 / -0.007, LDA raw -0.065 / -0.061; pool 6: diag EB +0.0028 / -0.0038, LDA EB -0.006 / -0.016.
  -> shrinkage works as intended (LDA raw -> EB recovers ~0.05), but the optimum on current data = ~equal weights.
  Full-Sigma LDA harmful (correlated models -> +-1 weights). For frac75: run diag-EB with 63k held-out rows (SE2 ~8x
  smaller, tau2 from 28 sessions); helps only if tau2 >> sigU2 there.
- 21:45 UTC (server clock) wake: NOTE the times on entries since "21:35 UTC" above were written in local time (CEST,
  UTC+2) but labelled UTC; true UTC = label - ~1.5-2 h. Server: emb2 still on run 1 (emb1_s1, ~20k steps), emb_ph1_s0
  after -> emb2 done ~22:50 UTC; frac75 pair ~00:00, phbase ~01:10, held-out scoring ~01:20 UTC. Kaggle
  train-export-all running. Nothing new to evaluate.
- ~22:00 UTC user: why only Sherlock held out? -> frac75 held-out set now 28 Sherlock + 7 of 28 TheMoth train sessions
  (configs/frac75_heldout.json; all f75 configs' session lists regenerated before frac75 started): 22.5% of train
  words, 69,559 scored held-out rows. carveout_opt.py F75 = 0.225. Finding: TIMIT (14) and MOCHA (4) sessions ALL
  contain val/test zones -> ~10k of the 21.8k val+test words are within-seen-session rows (sentences held out from
  sessions the models trained on); Sherlock + TheMoth val/test rows are whole unseen sessions.
- ~22:10 UTC user: guard against session luck in the queued experiments too. queue2 now (UTC ETA):
  frac75 pair (~00:00) -> phbase pair (~01:10) -> score 21 models on 35 held-out sessions (runs/export/frac75_heldout)
  -> f75_durph s0,s1 (~02:35) -> score frac75 pair + f75_dur pair (runs/export/f75dur_heldout, ~02:45) -> dur2, dur3
  full-data seeds (~04:30) -> f75_hmatch, f75_whole, f75_ph2x (~06:45) -> score all 26 (runs/export/heldout_all) -> fills.
  RULE: hypotheses are decided on the frac75 split (variant vs ph_frac75 pair on 70k held-out rows from 35 unseen
  sessions, plus the UNSEEN-session part of val+test = Sherlock + TheMoth rows); full-data runs are only final members.
  Report val+test results also restricted to Sherlock/TheMoth rows (TIMIT/MOCHA rows are seen-session zones).
- ~22:25 UTC analysis/heldout_spec.py (ready for frac75 data): transfer slope measured DIRECTLY as regression of
  specialisation between disjoint halves of the held-out SESSIONS (replaces the EB moment estimate, which over-kept
  32-65% vs ~25% measured), Spearman-Brown to the full set, frequent vs rare words; CALIBRATION check = predicted
  persistence vs measured slope held-out -> val+test unseen-session rows (Sherlock + TheMoth); diagonal d' weights,
  level+spread-preserving columns; scored on all and unseen-session val+test rows vs the equal OOS pool.
  Run: python analysis/heldout_spec.py frac75_heldout 17,18 ph_frac75_s0,ph_frac75_s1 (later: f75 variants too).
- ~22:45 UTC analysis/validate_slope.py (validate the transfer-slope estimator on val/test, 17 models): session
  halves alone OVER-predicted persistence (0.50-0.67 vs measured 0.24) because TIMIT/MOCHA repeat sentence texts
  across recordings (985/1516 TIMIT chunks, 274/275 MOCHA; only 21 texts shared val<->test). With halves disjoint in
  recordings AND texts: predicted 0.18 / 0.20 vs measured 0.21 / 0.23 -> CALIBRATED (slightly conservative).
  Weighting with this shrinkage vs equal-17: +0.0051 / -0.0009 (~ submitted-6 level; no real gain at persistence ~0.2).
  heldout_spec.py updated: text-disjoint halves + text-disjoint unseen val/test rows.
- ~22:00 UTC user left. Wake-ups: (1) event watcher scratchpad/watch_runs.sh (background; exits = wakes me on any new
  queue2.log line / RUN_OK / export FAILED / server unreachable 20 min) -> re-arm after each event; (2) cron :13/:43
  (night plan) and (3) backup cron :28/:58 (also re-arms the watcher) -> a wake every 15 min, so a usage-limit gap only
  skips individual wake-ups. Kaggle train-export-all has its own background fetcher (task b8xdjcagz).
- 22:15 UTC emb1_s1 (emb aux, control settings): pooled 0.6594 (val .6519 / test .6792) = BEST single so far;
  emb mean of 2 seeds .648 vs control-settings singles .630 (+0.018; val and test both up) -> winner rule met.
  Gains on UNSEEN-recording corpora: Sherlock +0.023 (z 4.5), TheMoth +0.027 (z 3.5), TIMIT +0.008; pause >= .3 s
  +0.040; 6+emb1_s1 ensemble gain -0.0001 (dur1_s0: +0.005). Complementary to dur (dur: long words, TIMIT/Moth).
  Queued (user rule: decide on the 75% split): f75_embph (f75_emb_ph_s0, s1) right after f75_durph (both scored in
  runs/export/f75dur_heldout, ckpts_f75dur.json now 6 models); full-data emb_dur_s0 (emb + dur aux) after dur3.
  Queue now ends ~08:50 UTC (cut-off 09:15); drop f75_ph2x if behind.
- 22:20 UTC emb_ph1_s0 (emb + phoneme aux, full data): MACRO pooled 0.6388 (val .6285 / test .6490) ~ phoneme
  singles (ph1 .644, ph1_10p .639/.646) -> no macro gain on top of phoneme; 6+model -0.002. Row-weighted hit rate
  vs all 17 +0.017 (last word +0.051 z 5.1, Sherlock +0.029) -> gains on frequent words only. NOTE: where_gain.py is
  row-weighted (frequent words dominate); decisions use MACRO (eval_new.py). Emb (2 base seeds .636/.659) stays a
  candidate; f75_embph pair will decide. frac75 pair started 22:16 UTC. Watcher re-armed.
- 22:35 UTC Kaggle train-export-all: 96 sessions in budget (+8 earlier = 104 of 158; 201,789 scored train rows after
  dropping fold units; analysis/cache/train_all_per50.npz). train_strengths.py on 11x the rows: memorisation gap
  unchanged (submitted 6: .760 train vs .678 val+test); per-word specialisation train vs val+test r = +0.111 (18k rows:
  +0.126) -> sample size was not the limit, as predicted. Train-fitted per-word weights: pool all k20/k50 +0.003/+0.003,
  k100 -0.004; pool 6 all negative; Caruana on train -0.006 (picks wsd .38 again). CLOSED. Remaining 54 sessions
  appended LAST in queue2 (configs/sessions_rest.json -> runs/export/train_rest) for completeness; dropped if late.
- 22:40 UTC frac75 pair: data/eval preload took ~19 min (started 22:16, training from 22:35; 588,105 train words). Watcher false alarm (empty baseline) fixed; re-armed.
- 23:05 UTC frac75 pair done (s0 early-stopped 14k, best 8k, 1123 s; s1 20k, best 14k): pooled macro .6463 / .6222
  (mean .634; val .641/.606, test .665/.651). Old full-data phoneme singles .639-.646 (different settings). Matched
  full-data controls ph_base_s0/s1 running (phbase started 23:01 UTC, ~00:15) -> data-cost verdict then.
- 23:35 UTC ph_base_s0 (full-data control) pooled .6327 (val .623 / test .651) vs frac75 pair .646/.622 -> no visible data cost so far (seed noise ~.02); waiting for ph_base_s1 (~00:05 UTC).
- 00:00 UTC DATA COST (ph_frac75 pair, 22.5% of train words held out, vs ph_base pair, full data, same recipe):
  singles .634 vs .637 (-0.002), unseen-recording rows .637 vs .640 (-0.003); pair ensembles .663 vs .664 (-0.001),
  unseen rows .667 vs .670 (-0.0025). Small (seed SE ~.01): holding out ~20% costs ~0.002-0.003. Held-out scoring of
  21 models on 35 sessions running (started 23:53 UTC).
- 00:25 UTC CARVE-OUT VERDICT (35 held-out recordings, 69,559 rows, out-of-sample pair ph_frac75_s0/s1):
  heldout_spec.py: within-pool transfer slope (recording+text-disjoint halves) 0.41 (sd .17; frequent words .84,
  rare .33) but measured persistence held-out -> val+test unseen rows 0.20 -> calibration FAILS on whole recordings
  (Sherlock1 ses-11/12 run-2 differ more from the pool than pool halves from each other). Calibrated diag weighting:
  +0.0006 (all), -0.0013 (unseen rows). carveout_opt.py: pair reliability .86, held-out -> val+test r .47 (corrected
  .63); cost D = -0.001 (pair ens); pair-measured weighting gain on val+test NEGATIVE at every f (-0.002..-0.008);
  17-model projection best net +0.0039 at f=.15 < +0.005 -> DECISION f = 0 (no carve-out). Specialist weighting closed.
- 00:45 UTC (after a usage-limit gap ~00:25-00:40, nothing missed) f75_dur_ph_s0 (dur aux ON TOP OF phoneme, 75%
  split) vs ph_frac75 pair: pooled -0.0004, val -0.002, test -0.003, unseen rows -0.006 -> first seed shows no gain
  on top of phoneme (phoneme aux may already carry the timing/length signal; dur1_s0 gained vs BASE controls).
  s1 running; held-out (70k rows) verdict after f75_embph + scoring (~02:15 UTC). Queue unchanged.
- 01:12 UTC f75 dur+ph pair (.634/.643) vs ph_frac75 pair (.646/.622): pooled +0.004, val +0.0015, test +0.000, unseen rows +0.0014 -> below the +0.010 winner bar on val+test; held-out verdict after scoring (~02:15). Watcher had gone silent (stuck); killed + restarted.
- 01:40 UTC f75 pairs vs ph_frac75 controls (val+test macro; analysis/f75_compare.py):
  dur+ph .634/.643: pooled +0.004, val +0.002, test 0.000, unseen +0.001 -> no gain on top of phoneme.
  emb+ph .610/.628: pooled -0.015, val -0.017, test -0.016, unseen -0.012 -> WORSE on top of phoneme (s0 stopped
  after 1179 s). Matches full-data emb_ph1_s0 (= phoneme level). Reading: dur, emb and phoneme aux all add similar
  structure to the base recipe (+~0.018 each vs base controls) but do not stack. Held-out (70k rows) scoring running.
- 01:45 UTC HELD-OUT VERDICT (analysis/heldout_compare.py; 35 recordings, 69,559 rows; recording bootstrap):
  ph controls .6830 / .6827 (!). dur+ph .6833/.6783 -> -0.002 (sd .002); emb+ph .6732/.6821 -> -0.005 (sd .0025).
  Sherlock rows: dur -0.003, emb -0.007; TheMoth (6.4k rows): dur +0.007 (sd .008), emb 0.000.
  -> neither aux helps on top of phoneme (they add the same structure as phoneme to the base recipe, no stacking).
  KEY: the same two control seeds differ by .024 on val+test but .0003 on 35 recordings -> most of the "seed noise"
  on val+test is model x recording luck. The many-recording held-out set is the reliable referee.
  Implication for finals: phoneme recipe is the reference; full-data dur seeds (base+dur, running) remain ensemble
  candidates (6+dur1_s0 = +0.005 on val+test) but are not a better recipe than phoneme.
- 01:50 UTC dropped configs/server_embdur.json from queue2 (aux objectives do not stack). Queue: dur2 (running) -> dur3 -> f75_hmatch -> f75_whole -> f75_ph2x -> score all -> train_rest -> fills.
- 01:50 UTC analysis/final_candidates.py (ensembles, val+test macro; pooled/val/test/unseen rows):
  submitted 6 .6782/.6717/.6986/.6885; 6+dur1_s0 .6832/.6776/.7030/.6911 (+.005/+.006/+.004/+.003, best so far);
  6+dur+emb1x2 .6795; 6+ph_base x2 .6786; 6+dur+ph_base .6816; ph3+ph_base+dur .6807; all 15 full-data .6837
  (unseen .6862). Re-run when dur1_s1-s3 land (~02:45 / ~03:20 UTC) -> morning candidates.
- 02:20 UTC dur1_s1 (full data): .6443 (val .627 / test .669); 6+dur1_s1 -0.0006; 6+dur(2) .6784 (unseen .6841) = submitted-6 level -> dur1_s0's +0.005 was seed x recording luck (consistent with held-out verdict). dur1_s2 running, s3 next.
- 02:55 UTC dur1_s2 .6520 (val .638 / test .682); 6+dur(3) .6818 / val .6738 / test .7043 / unseen .6884 (+.004/+.002/+.006/.000 vs submitted 6). dur1_s3 running (~03:30).
- 03:20 UTC make_submission.py reproduces sub_base3ph3_dasc075_avail1.5_shift0.06_t1.csv bit-exactly (13 s, CPU): --tau-sent 1 --tau-word 1 --shift-sent 0.06 --extra-scores server_runs/dascoli_all/holdout_dascoli_scores.npz --extra-w-sent 0.75 --extra-w-word 0 --extra-min-avail 1.5 + 6 ckpts. dur1_s0-s2 best.pt fetched to server_runs/dur*/.
- 03:30 UTC dur1_s3 .6447. Candidates with 4 dur seeds (pooled/val/test/unseen): submitted 6 .6782/.6717/.6986/.6885;
  6+dur4 .6802/.6747/.6975/.6809; dur4 only .6711; ph3+dur4 .6793; ph3+ph_base2+dur4 .6838/.6754/.7041/.6856;
  6+dur4+ph_base2 .6816/.6724/.7035/.6840; all 18 .6800. -> nothing beats the submitted 6 consistently (all within
  +-.005 pooled; submitted 6 best on unseen-recording rows). MAIN PICK unchanged. Built (NOT submitted) diverse
  alternatives with the same 0.667 recipe: submissions/sub_{old6dur4,ph3phb2dur4,old6dur4phb2}_dasc075_avail1.5_shift0.06_t1.csv.
  f75_hmatch started 03:15 UTC.
- 03:40 UTC f75_hmatch_ph_s0 (holdout-matched crops, no jitter, on ph recipe, 75% split) vs ph_frac75 pair on val+test: pooled +0.004, val -0.002, test +0.016, unseen rows +0.008. Held-out (35 recordings) verdict after final scoring (~05:00 UTC). f75_whole running.
- 03:55 UTC f75_whole (whole-sentence crops, max 20 s) THRASHED: GPU 8.6 GB + allocator OOM warnings, RAM -> 5.7 GB
  swap, 0% GPU, no training step in 16 min -> killed (queue2 logged it as done). Hypothesis dropped for tonight (would
  need fewer workers/buffer). Removed from configs/ckpts_all.json (repaired after a bad sed). An ad-hoc concurrent
  hmatch held-out scoring was stopped and moved to the TOP of queue2 instead (running since 03:54) -> then f75_ph2x
  -> score all -> train_rest -> fills. Lesson: never pkill -f with a pattern that occurs in the ssh command itself.
- 04:00 UTC HELD-OUT hmatch (f75_hmatch_ph_s0, 1 seed) vs ph_frac75 pair: all -0.003 (sd .003), Sherlock -0.002, TheMoth +0.015 (sd .012) -> no gain (val+test test-split +0.016 was recording luck). f75_ph2x started 03:55 UTC.
- 04:22 UTC f75_ph2x_s0 (d512 depth10, lr 3e-4, 75% split): early-stopped, best val loss -4.180 (controls -4.155); val+test pooled .612 (-0.022 vs controls; val -0.029, test -0.021, unseen -0.019) -> 2x model worse (same pattern as big14k: bigger does not help at this data size / with these settings). Final held-out scoring of 27 models running (started 04:18).
- 04:40 UTC FINAL HELD-OUT TABLE (35 recordings / 69,559 rows; vs ph_frac75 pair .6829; recording-bootstrap sd):
  dur+ph -0.002 (.002) | hmatch -0.003 (.003) | emb+ph -0.005 (.0025) | ph2x -0.015 (.003) | whole: not run (thrash).
  -> NO hypothesis beats the phoneme recipe on unseen recordings. MEMORISATION at the selected checkpoints (same
  recordings, models that DID train on them): ph_base .7385/.6979 (+0.035; s0 +0.056, s1 +0.015), submitted 6
  .695-.757 (+0.034; ph1_10p_s0 .757 most). Sherlock +0.03, TheMoth +0.07 in-sample inflation.
  Queue: train_rest scoring (54 sessions, ~05:05) -> fill seeds (ph recipe, full data).

## MORNING SUMMARY (2026-10-16, written ~04:45 UTC; deadline 12:00 UTC; 10 submissions available today)
1. Data cost of holding out 22.5% of training words (35 whole Sherlock/TheMoth recordings): ~-0.001..-0.003.
2. Specialist weighting (per model x word): CLOSED. Real within recordings, but persistence to new recordings ~0.2;
   calibrated EB/discriminant weighting = equal weights; carve-out optimiser: f = 0 (best net +0.004 < +0.005).
3. Seed noise on val+test is mostly model x recording luck: same two seeds differ .024 on val+test, .0003 on 35
   recordings -> held-out recordings are the reliable referee; val+test single-model differences < ~.02 are noise.
4. Hypotheses on 35 unseen recordings vs phoneme recipe: dur -0.002, hmatch -0.003, emb -0.005, 2x -0.015 (whole: not
   run). Each aux helps the BASE recipe (~+0.018 on val+test) but nothing stacks on phoneme.
5. Memorisation at selected checkpoints: +0.035 in-sample inflation (TheMoth +0.07).
6. Candidates (val+test pooled/val/test/unseen): submitted 6 .678/.672/.699/.689 (best unseen); 6+dur4 .680;
   ph3+ph_base2+dur4 .684/.675/.704/.686; 6+dur4+ph_base2 .682. None consistently better.
   RECOMMENDATION: keep sub_base3ph3_dasc075_avail1.5_shift0.06_t1.csv (0.667) as THE pick. Optional diverse
   alternatives built (NOT submitted): submissions/sub_{old6dur4,ph3phb2dur4,old6dur4phb2}_dasc075_avail1.5_shift0.06_t1.csv.
   Kaggle final = best public unless manually selected -> select the 0.667 file manually (Submissions tab).
- 05:00 UTC ALL training data scored (158 sessions, 300,865 scored rows; analysis/cache/train_full_per50.npz): train vs val+test specialisation r = +0.112 (unchanged from 18k/202k rows); train-fitted weights k50 +0.001, Caruana -0.005. Closed for good. Queue: fill seeds (ph_fill_s10 started 04:49).
- 05:15 UTC ph_fill_s10 (ph recipe, full data) pooled .623 (val .612 / test .644), 6+model -0.003. ph_fill_s11 running.
- 05:40 UTC ph_fill_s11 done; fill_s12 running.
- 05:45 UTC ph_fill_s11 pooled .6445 (val .635 / test .671), 6+model -0.004. (Fetch race: wait for 'ok <name>' in runs/export/auto/log.txt, not file existence.)
- 06:05 UTC ph_fill_s12 .6447 (6+model +0.000). Ensembles: 6 + all new ph (ph_base x2 + fills x3) .6819/.6729/.7057/.6873; all ph full-data (ph3 + 5 new) .6786/.6656/.7075/.6800 -> still no consistent gain over submitted 6 (unseen .6885). fill_s13 running.
- 06:35 UTC ph_fill_s13 done; fill_s14 running (last useful start; user back ~07:00).
- 06:40 UTC ph_fill_s13 .6544 (6+model +0.005). Ensembles: 6 + all new ph (6 new) .6846/.6734/.7089/.6881; all ph full-data (ph3 + 6 new) .6818/.6683/.7082/.6912 vs submitted 6 .6782/.6717/.6986/.6885 -> pooled +.004-.006 but mixed across val/unseen; within recording-luck range.
- 06:50 UTC built (NOT submitted): submissions/sub_{old6ph6new,ph9}_dasc075_avail1.5_shift0.06_t1.csv (6+6 new ph seeds; ph3+6 new ph).
- 07:05 UTC ph_fill_s14 .6474 (6+model +0.007). Ensembles with 7 new ph: 6+all new .6821/.6698/.7071/.6881; all ph (10) .6830/.6691/.7117/.6868 -> unchanged picture (pooled +.004-.005, val/unseen flat). fill_s15 running (finishes ~07:40; would still fit a rebuild before 12:00). Built CSVs use 6 new ph seeds (s10-s13 + ph_base x2).
- 07:35 UTC ph_fill_s15 .6439 (+0.004 to 6). 6 + all 8 new ph (14 models) .6855/.6776/.7052/.6941 vs submitted 6 .6782/.6717/.6986/.6885 -> first candidate ahead on ALL FOUR (+.007/+.006/+.007/+.006). Built (NOT submitted): submissions/sub_old6ph8new_dasc075_avail1.5_shift0.06_t1.csv. fill_s16 running; queue stops 09:16 UTC.
- 07:56 UTC ph_fill_s16 .6315. 6 + all 9 new ph (15) .6868/.6777/.7080/.6934 (still ahead on all four: +.009/+.006/+.009/+.005). Built CSV has 8 new; adding s16 is a 13 s rebuild. fill_s17 running.
- 08:20 UTC ph_fill_s17 .6499. 6 + all 10 new ph (16) .6890/.6791/.7121/.6948 (+.011/+.007/+.014/+.006 vs submitted 6). Built (NOT submitted): submissions/sub_old6ph10new_dasc075_avail1.5_shift0.06_t1.csv. fill_s18 running (~08:45).
- 08:45 UTC SUBMITTED (user OK): sub_old6ph10new_dasc075_avail1.5_shift0.06_t1.csv -> public 0.617 (vs 0.667 for the
  submitted 6; Oct 16 UTC: 1 of 10 used). Holdout = 156 sentences (868 rows) + 92 ISOLATED words, which val+test
  ensemble comparisons never covered; new ph seeds look weaker on isolated words (latest-eval val_word tau.5 bacc10
  .27-.34 vs old .32-.36). Proposed next: hybrid = 16 models on sentence rows, old 6 on isolated rows (--word-ckpts);
  awaiting user OK. All-ph ensemble (ph3 + 10 new) ~ tied with 6+10 on val+test.
- 08:50 UTC user: no jitter? Never tested cleanly (hmatch removed only crop_jitter .04 and changed the mix; q_jitter .02 stayed). Queued at TOP of queue2: configs/server_f75_nojit.json (ph recipe, 75% split, crop_jitter=q_jitter=q_shift=0) + held-out scoring vs ph_frac75 pair (runs/export/nojit_heldout). ETA ~09:25-09:35 UTC.
- 09:05 UTC ISOLATED-WORD rows as own task (analysis/iso_weights.py; val+test 'word' windows, 7,774 rows, 20 models;
  PROXY: words cut from continuous speech): old6 .355 (val .378 / test .339); 16 .360 (.375/.353); ph3 .374
  (.396/.364); base3 .325; 10 new ph .362; all 20 .362. Calibrated global weights (simplex, balanced NLL, CV lam):
  val->test .367 (old6 .339, 16 .353), test->val .388 (old6 .378, 16 .375); weights ~0 on base models.
  -> base models HURT isolated rows; ph3 alone is the simplest consistent winner (+.018 val, +.025 test vs old6).
  -> the 16-model file is NOT worse on isolated rows (proxy), so isolated rows do not explain its 0.617.
- 09:20 UTC RETRACT the isolated-row recommendation (ph3 for isolated rows): the val 'word' set is 1 s windows from
  continuous speech, dominated by duration/next-onset cues (earlier: duration-only GBM .52-.54 vs MEG .35), which real
  isolated holdout words lack. Silence-on-both-sides subset (closest proxy): only 26 rows / 3 words (>=0.3 s) -> no
  usable validation for isolated rows. No evidence in STATUS that base models are better on isolated rows either.
  Isolated-row choice is unvalidatable here; keep the 0.667 file's choice (old6, tau 1, no d'Ascoli) unless the user
  wants a public-LB A/B (only 92 rows -> likely within LB noise).
- 09:15 UTC NO-JITTER (f75_nojit_ph_s0: crop_jitter = q_jitter = q_shift = 0, ph recipe, 75% split, 1 seed) vs ph_frac75
  pair on 35 held-out recordings: -0.009 (sd .003); Sherlock -0.012 (sd .003), TheMoth +0.026 (sd .009); val+test pooled
  -0.010 (val -0.001, test -0.011, unseen -0.005) -> jitter HELPS overall (keep it); TheMoth opposite (6.4k rows).
- Unseen-recording rows of val+test: 4,697 rows, 1,628 chunks, only 4 recordings. SD of an ensemble score: 0.011 (chunk
  bootstrap), 0.025 (recording bootstrap). SD of a paired DIFFERENCE between two ensembles (16 vs old6): 0.005
  (chunk) / 0.0055 (recording); 16 - old6 = +0.0063 -> ~1.2 SD.
- 09:25 UTC subset selection without p-hacking: greedy Caruana fitted on one split, judged on the other: val->test .7008 (rules: 16 .7121, all 13 ph .7096, all 20 .7056, old6 .6986); test->val .6765 (16 .6791, all 13 ph .6780, all 20 .6762, old6 .6717). Search loses to simple rules both ways -> use a rule (all phoneme-family models / the 16), not a searched subset.
- 09:35 UTC LM RECONSIDERED (user asked): earlier verdict "LM files = LB noise, far worse in private" was too strong.
  Natural-val test predicted beta .5 -> -0.130 (0.688 -> 0.558), i.e. public ~0.54 expected; observed 0.676 / 0.688 =
  ~4 SD above -> our validation does NOT represent the holdout for LM effects (holdout far more LM-friendly). Public
  does not show a clear gain either (+.009/+.021 within paired noise; 0.688 = max of 4). Fair: beta ~.5 neutral to
  slightly positive on holdout; beta 1 too strong. Kaggle default (no manual selection) = 0.688 LM file.
  Options offered: select LM file as hedge; LM-wide rescoring of the 16-model file on the server (~30-45 min).
- 09:45 UTC language-prior recap for user: LM-context fusion (C) -0.001 +- .003 pooled; emb aux (BERT ctx embedding, training-time prior) +0.018 on base recipe (best single .659) but no stacking on phoneme (held-out -0.005) and no ensemble gain: 16 .6890/.6948 unseen; 16+emb2 .6877/.6917; 16+emb2+dur4 .6835/.6869 -> keep the 16.
- 09:20 UTC (server clock) cut-off: queue2.stop set (fill_s19 = last run, finishes ~09:35). ph_fill_s18 .6328 (6+model -0.002). With 11 new ph: 6+all new (17) .6872/.6782/.7110/.6918; all ph (14) .6889/.6791/.7137/.6928 vs the submitted 16 .6890/.6791/.7121/.6948 -> plateau; the 16-model file stays the rule-based candidate.
- 09:40 UTC ISOLATED-WORD EXPERT (analysis/iso_expert.py, LOCAL CPU, user: do not load the server): isolation processing
  = 1 s from onset, MEG from the next word's onset on replaced by real pause MEG (same session). Spliced val (2,534 rows,
  fair isolated proxy): existing singles .246-.273, old6 .266, ph3 .270 (vs ~.35 unspliced -> ~2/3 of old 'isolated'
  skill was next-word/duration cues). Fine-tuning ph1_10p_s0 on spliced train words (74k, 24 local sessions): 100 steps
  .297, 200 steps .320 (+.054 vs old6). Server: LM-wide rescoring of the 16 file running (lm16.log); fill_s19 last run.
- 09:55 UTC CURRICULUM test (user: first single words, then sentences): lb/data.py TrainCrops splice_single (isolated-
  word processing of single crops, smoke-tested locally) + lb/train.py init_ckpt. Server runs/curr1 (curr_iso: mix single
  1.0, splice, no phoneme aux, 8k steps, 18.9 it/s) -> runs/curr2 (curr_ph_s20 = fill recipe from curr1 last.pt).
  Compare with the 11 ph fill seeds (val+test .623-.654) + spliced isolated proxy. Expert (local): ~.32 at 1.5k steps.
- 10:30 UTC iso_compare.py (spliced val, 2,534 rows, 380 units, paired unit bootstrap): old6 .266, 16 .264, expert .339,
  16+expert .272; expert - old6 +.073 (z 2.8), expert - 16 +.074 (z 3.1), 16 - old6 -.002. SUBMITTED (user OK):
  sub_base3ph3_dasc075_avail1.5_shift0.06_t1_isoexpert.csv (sentence rows byte-identical to the 0.667 file, 92 isolated
  rows from the expert) -> public 0.66726. Oct 16 UTC: 2 of 10 used.
- 10:45 UTC SUBMITTED 5 files with expert isolated rows (LM.5 wide, LM.5 narrow, 16, timing-only, LM1.0): public scores identical to originals (.68772/.67566/.61744/.64277/.63542) -> isolated rows confirmed absent from public. NOTE: user's 'do not submit yet' arrived after these went through. Oct 16: 7 of 10 used.
- 10:55 UTC CURRICULUM curr_ph_s20 (8k steps spliced single words -> ph recipe): val loss curve min 3.970 @18k and stays
  3.99-4.02 to 28k (fill seeds: min 4.00-4.04 then rise to 4.10+ -> early stop); val_sentstart top-10 .668 (.675 @24k)
  vs fills .637-.662. Pooled val+test .6525 vs 11 fill seeds .6405 +- .0089 (z +1.3, 2nd best); 16+curr .6875 (no gain);
  spliced isolated .251 (phase-1 skill erased). User: it improves -> 2nd seed launched (runs/curr1b, curr2b; seed 21).
  Built (NOT submitted): sub_{old6ph10new_curr,old6_curr,curr_single}_dasc075_avail1.5_shift0.06_t1_isoexpert.csv.
- 10:50 UTC user: seed 21 phase 2 = ph + dur_aux 1 + emb_aux 1 (all single-model improvers) on top of the curriculum -> configs/server_curr2b.json run curr_ph_dur_emb_s21 (edited before phase 2 started). NOTE: no longer a pure replication of curr_ph_s20.
- 11:00 UTC queued seed 22 (= seed 21 recipe: curriculum -> ph + dur + emb aux) on server via run_currc.sh, starts after seed 21 (~11:30), done ~12:15 UTC (after deadline; for replication / possible late submission).
- 11:38 UTC seed 21 (curriculum -> ph+dur+emb): val loss 4.0056 (best of all); pooled .6714 (z +3.5 vs 11 ph seeds), unseen .688 = old6-ensemble level; in ensembles ~0 (ph14+s21 .6898/.6950). Expert ensemble (experts 0,1,3) on spliced iso proxy .362 (+.023 vs expert 0). Built (NOT submitted): s21single, ph14s21, LM16 wide, ph14, curr single, main - all with _isoens isolated rows.
- 11:39 UTC SUBMITTED (user OK): s21single_isoens 0.69145 (NEW BEST public), ph14s21_isoens 0.60744, LM16wide_isoens 0.64942.
  Oct 16: 10 of 10 used. Recommended manual final selection (10): s21single_isoens, base3ph3..._isoexpert (0.667),
  lm0.5_wide_isoexpert (0.688), ph14s21_isoens, old6ph10new_isoexpert (16), lm0.5_isoexpert (0.676),
  old6ph10new_lm0.5_wide_isoens, zero_meg_isoexpert (0.643), lm1.0_isoexpert (0.635), base3ph3 original (old iso hedge).
- 11:47 UTC user: build a seed-21-type ensemble -> queued seeds 23, 24 (run_curr_more.sh) after seed 22 (running). ETA s22 ~12:25, s23 ~13:15, s24 ~14:05 UTC. Then: s21-s24 ensemble vs equal-size phoneme ensembles on val+test; holdout CSV for a late submission.
- 14:05 UTC (post-deadline) seed-21 recipe (curriculum -> ph + dur + emb aux) replicated: val loss s21-s24 4.006/4.029/4.026/4.025
  (ordinary ph seeds 4.084-4.129); singles pooled .671/.662/.663/.673 (z +2.4..+3.6 vs 11 ph seeds). 4-model ensemble
  .6848 / unseen .6889 vs random 4-model ph ensembles .6757 / .6792 (beats 96% / 91%) -> gain survives ensembling.
  ph14 + 4 s21-type .6898 / .6959. Built (NOT submitted, late): sub_s21type4_..._isoens.csv, sub_ph14_s21type4_..._isoens.csv.
- 14:20 UTC LATE submission (user OK): sub_s21type4_..._isoens.csv -> public 0.66827 (not ranked; private pending). Private scores of all submissions not yet visible.

## 2026-11-07 timing-shortcut review (organisers reopen verification; email libribrain@robots.ox.ac.uk by 15 Nov AoE)
Rules (libribrain.com blog): only EXISTING pre-deadline submissions, unmodified; up to 2 per track (original + one
alternative); organisers tease apart brain vs timing; bar = significant improvement over benchmarks incl. noise-only.
Preprint arXiv 2609.40359 (subject 0, 50 words, balanced acc top-1): timing-only 22.9, joint MEG 22.3, joint synthetic
22.0, ISOLATED MEG 9.5, isolated synthetic 5.8 (chance 2).
analysis/brain_only_eval.py (local val, 2534 scored words / 943 chunks; top-1 / top-10 balanced acc, tau 1):
  iso_raw (independent 1 s windows): ensembles .064-.081 / .37; singles .04-.08 / .33-.39; noise .01-.04 / ~.20.
  iso_splice (next word removed): expert ens .047 / .362, expert0 .065 / .339, others .02-.06 / .23-.28.
  sentences real vs noise-MEG (same onsets): old6 .182/.688 vs .081/.537; seed21 .190/.681 vs .061/.434 (largest
  brain contribution, +.13 top-1 / +.25 top-10); timing_only model .099/.565.
  Private LB caveat: main 0.653 < timing-only file 0.666 on the real holdout.
- 2026-11-07 FULL brain-only table (analysis/brain_only_eval.py, cache analysis/cache/brainonly/, logs brainonly_eval2.log),
  local val 2534 words / 943 chunks, top-1/top-10 bal. acc., tau 1:
  sentences real vs noise-MEG: ph14+seed21 .197/.689 vs .089/.504 (+.108/+.185); 16 .188/.688 vs .094/.523;
  old6 .182/.688 vs .081/.537; seed21 alone .190/.681 vs .061/.434 (largest share); timing_only model .099/.565.
  iso_splice: expert ens .047/.362, experts .31-.35 top-10; phase-1 ckpts (curr_iso s20/s21) .016-.024/.30 but
  chance on raw windows/sentences (no context learned) and ineligible (never submitted).
  RECOMMENDATION for the organisers' email: original entry = our 10 selected; second existing submission =
  sub_ph14s21_dasc075_avail1.5_shift0.06_t1_isoens.csv (16 Oct 11:39 UTC). Caveats to state openly: d'Ascoli
  fusion (overlapping windows = the shortcut) on its sentence rows; private main 0.653 < timing-only 0.666.
  Email draft NOT yet written; deadline 15 Nov 2026 AoE, libribrain@robots.ox.ac.uk; user sends.

## 2026-11-07 portfolio study: could disagreement-trained models have exploited LB noise? (user curiosity)
- Closed form (analysis/diversity_optimum.py, sigma .05, 10 files, rho = .98 - 1.20 d): with our MEASURED cost of
  disagreement the optimum is d .12-.16 (Delta <= .01): E[max] +.029, P(> main+.10) 6.7%. If disagreement were FREE:
  d .48 -> E[max] +.059, P 14.9% (ceiling). Diversity training must make d ~.3-.4 cost <= ~.02 per file to pay.
- Loss derivation (analysis/derive_div_loss.py): L = CE + lambda * corr(prior-corrected, row-standardised 50-word
  logits, reference). Agreement terms vs top-10 disagreement over 465 model pairs: prob-dot corr +.01 (useless),
  LOGIT CORR -.98 (d = 1.145 - 1.001 A), soft top-10 -.98. lambda = (k_d/k_Delta) * c2 / c1, exchange rate
  k_d/k_Delta .076-.096 (targets d .15-.35). ERROR found+fixed: c1 first fitted on 50-way balanced NLL (0.153 ->
  lambda .5-.6); correct scale = training/selection CE (2001-way): c1 = 0.303 (16 runs, corr -.90) -> lambda* .25-.32.
- Implementation (lb/train.py, lb/data.py; smoke-tested locally incl. determinism): cfg crop_seed (deterministic
  crop sequence; TrainCrops.deterministic drops the time seed), div_cache_build {ckpts,out,steps} (score refs on
  the fixed crop sequence, running sum, per-batch fingerprints; append must reproduce them), div_cache + div_lambda
  (cached target per batch, fingerprint check aborts on mismatch). Online div_refs path also exists (slow).
- Chain (kaggle/make_divchain.py -> server configs/server_divc{1,2}.json, ~/libribrain2026/run_divchain.sh,
  log runs/divc/chain.log; via ~/llm/gpu-run --name libribrain-divchain): seeds 31-40, curriculum recipe of seed 21;
  phase 1 (single spliced words, crop_seed 4242, cache runs/divc/p1_cache seeded with curr1b/curr_iso_s21/last.pt)
  and phase 2 (ph+dur+emb, crop_seed 4343, cache p2_cache seeded with seed 21 best.pt); each model disagrees with
  the mean of ALL previous (seed 21 + earlier chain models). First launch (lambda .55) stopped at p1_s31 step 2500
  (corr -.87; CE unharmed 5.62 vs 5.63 normal - user: anti-correlation in phase 1 is fine); moved to runs/divc_old.
  RELAUNCHED 2026-11-07 ~12:35 UTC with lambda .28. ETA ~13-14 h. Then: Delta and d vs main ensemble and between
  chain models on val, plug into the closed form; late submissions only with user OK.
- tichubot MMD run (other project) was PAUSED by graceful SIGINT 12:14 UTC for this (latest.pt @ 73,966,592 games,
  noted in ~/tichubot/MEMORY.md). run_divchain.sh RESUMES it automatically at the end (~/mmd_runs/launch.sh).
- 2026-11-07 ~20:45 UTC corr-chain RESULT (2 phase-2 models; then stopped, moved to runs/divc_old_corr): p2_s31 (vs seed 21
  only) COLLAPSED: top-10 .380 (d vs s21 .61, logit corr -.11); p2_s32 (vs s21 + s31): .652 / unseen .663, logit corr
  .28 but top-10 d vs s21 only .257 (controls s21-s24: .23, corr .90) -> GOODHART: the model scrambles low-ranked words.
  Closed form with measured numbers (sigma .05): main + 9 control seeds E[max] +.022, P(>+.10) 4.3%; main + 9
  p2_s32-type +.015, 3.2% -> corr-trained diversity is worse than plain seeds. Cache builds took 75-97 min (not 30).
- RESTART 2026-11-07 21:14 UTC with SOFT TOP-10 OVERLAP: A = sum_c s_c s_ref,c / 10, s = sigmoid((z - z_10th)/0.5),
  z = prior-corrected logits (div_kind "top10", div_temp 0.5); calibration d = 1.546 - 2.062 A -> lambda* = rate *
  2.062 / 0.303 = .52-.65 -> 0.55; HINGE div_target 0.604 (d* .30): loss += 0.55 * relu(A - 0.604). Smoke-tested
  (determinism + training). Same chain layout (seeds 31-40, both phases, all-previous refs), fresh caches.
  Phase 1 overlap starts ~.50 (< target). ETA ~20 h (phase-2 cache builds ~75-95 min each).
- 2026-11-08 BENCHMARK CODE: preprint code github.com/neural-processing-lab/SimpleB2T (notebooks 01_overlap_and_timing,
  02_simpleb2t; data via pnpl ClinicalCommunication; NO pretrained checkpoints, own split; ~200 GB disk, 48 GB GPU
  for the full LM workflow). Competition reference models: github.com/neural-processing-lab/MEG-XL.
- 2026-11-08 analysis/vs_dascoli_isolated.py: SAME 1308 Sherlock1 ses-11 competition words, each decoded alone (1 s from
  onset): ph14+seed21 (nominated) .061 / .381 top-1/top-10; seed21 .055/.396; old6 .041/.368; expert ens .050/.255;
  d'Ascoli reference (our all-data reproduction) .025/.268 (col-centred; raw .017/.242). Nominated - d'Ascoli: top-1
  +.036 (z 2.5), top-10 +.113 (z 3.4). Timing-free, the competition reference is ~chance; ours clearly above.
  Running: isolated eval on val+test unseen recordings (Sherlock ses-11/12 run-2, TheMoth ses-29/30; ~4.7k words),
  cache analysis/cache/brainonly_valtest, log brainonly_valtest.log.
- 2026-11-08 isolated eval on VAL+TEST unseen recordings (Sherlock1 ses-11/12 run-2, TheMoth ses-29/30; 4697 words;
  analysis/cache/brainonly_valtest*): top-1/top-10, tau 1. iso_raw: ph14+seed21 (nominated) .072/.375; 16 .068/.367;
  old6 .058/.369; seed21 .052/.356; expert ens .052/.265. Noise input: .017-.025/~.20. iso_splice: expert ens
  .047/.366 (best top-10), others .03-.04/.25. Bootstrap SD top-1 ~.005. Verdict: noise-only benchmark beaten by >10 SD;
  competition reference (d'Ascoli reproduction, isolated, ses-11) .025/.268 beaten; preprint isolated decoder 9.5%
  top-1 (own split) NOT beaten (ours 7.2%).
- 2026-11-11 TIMING REVIEW SUBMISSION PREPARED (user sends the email): nominate 57267734 (ph14 + seed 21 ensemble,
  isolated rows = expert ensemble); original entry 57265974 (best selected, LM file, private .684). Team/username Picu.
  Package verification/pkg_57267734 (deadline code: lb/train.py, lb/data.py restored from Claude file history;
  reproduces the submitted CSV byte-identically, verification/check_package.py). PUBLIC repo (user OK):
  https://github.com/rumos-agents/libribrain2026-deep-57267734 (code, configs, README, NOTE incl. "also uses the
  shortcut, but less" + controls); checkpoints as release v1-submission-57267734 (3 tars). Email draft:
  verification/EMAIL_DRAFT.txt. Seed-21 recipe x4 (s21-24, ineligible) isolated .065/.374 vs nominated .072/.375.
- 2026-11-11 user SENT the timing-review email (nominating 57267734, repo rumos-agents/libribrain2026-deep-57267734). Keep repo + release online; watch for organiser replies; winners ~1 Dec.
- 2026-11-11 DIVCHAIN RESULT (soft top-10 overlap, lambda .55, hinge .604, seeds 31-40; analysis/eval_divchain.py; s31-33
  re-exported on server CPU as divtop_s31-33 because auto-export kept the stale corr-chain files): the term buys
  disagreement (d vs main .32-.46 vs controls .19-.21; pairwise .40 vs .23) but at a large accuracy cost: pooled
  .50-.61 (mean Delta .121) vs controls .66-.67 (Delta .023). Val CE -4.38..-4.52 vs -4.01..-4.03. Portfolio (best of
  10, sigma .05): chain E[max] +.002, P(>+.10) 2.3%; control seeds +.023, 4.6%. -> disagreement training LOSES;
  exchange rate in training ~ .1 accuracy per .15 d, far worse than the closed form's break-even (~.02 per .3 d).
  Study closed.
- 2026-11-11 DIVCHAIN DIAGNOSIS: training-crop mean agreement stayed .45-.51 (< hinge .604) all of phase 2 -> the
  damage came from the PER-ROW hinge (penalises confident, correct rows) + target set at d*=.30, off the measured cost
  frontier (optimum d .12-.16), + A->d calibration taken on val, not on training crops. FIX: lb/train.py div_hinge="mean"
  (smoke-tested). Calibration on server CPU (analysis/calib_div_train.py -> runs/divc_calib/a_train.json, 1500 batches).
  Server queue: nonlinear_wo round 2 (other project; P2 LR check -> P3 18x4x -> P4 18x16x, ETA ~15/16 Nov) is running;
  tichubot was stopped 2026-11-09 12:01 UTC by someone else (not resumed by us). Waiter kaggle/wait_then_divchain2.sh
  (log runs/divd/wait.log, sentinel DIVCHAIN2_DONE): after calibration + nonlinear_wo complete + GPU free ->
  make_divchain2.py (target d* = natural seed d + .05, A* and lambda from the fit) -> chain seeds 41-50.
  NOTE: natural seeds already disagree d .23 > closed-form optimum .14 -> expected gain from div training is small.
- 2026-11-11 22:25 UTC CHAIN 3 DESIGN (user: no empirical conversion needed): analysis/rho_vs_hitcorr.py shows the
  private-score correlation rho of two submissions = class-weighted correlation of their TRUE-WORD top-10 hits (91 pairs:
  r .967, MAE .030 = bootstrap noise). So the loss term is corr(soft true-word hit, mean hit of previous models) over the
  batch (lb/train.py div_kind "hitcorr", linear, no hinge), lambda = 0.074 acc/rho (closed form at Delta .02, rho .70 -
  natural seeds' rho) / c1 .303 = 0.25. Smoke-tested. Calibration job + old waiter stopped (CPU only; GPU never used).
  Waiter kaggle/wait_then_divchain2.sh (log runs/divd/wait.log, DIVCHAIN2_DONE) starts chain 3 (seeds 41-50, configs
  server_divd{1,2}.json) after nonlinear_wo round 2 completes and the GPU is free.

## 2026-11-14 why our timing-only model was weaker than the Deep-2nd timing model (user question)
Source: rumoschilling/pnpl-2026-verification (private fork of jordan-g1's package + paper code; rumos-agents invited).
Their scored entry = timing-only (no MEG): 47 gap/position/pace features per word, whole native sentences, class-weighted
CE over 50 words + vocabulary term, DistilBERT pretrained on LibriSpeech onsets, 6 seeds; private 0.758 (ours 0.666).
Their ablations (dev): small 70k transformer no pretraining 0.713 (3 seeds 0.722); DistilBERT +0.017; LibriSpeech +0.012.
analysis/timing_gap.py (their small model trained on OUR train split, scored on the 2534 val words of our cached zero-MEG
preds, selection on test split, single seed; log analysis/cache/timing_gap/run.log), balanced top-10:
  ours zero-MEG ViT (tau 1)                      .565
  theirs, <=8-word chunks, gap features           .631
  same + onset jitter sd 20 ms (our augmentation) .592
  same, absolute-time sinusoids instead of gaps   .553  (= our input form -> reproduces our level)
  theirs trained + scored on whole sentences      .680  (same words); chunk-trained model on whole sentences .451,
  sentence-trained on chunks .514 -> format mismatch costs .12-.18.
=> causes: (1) no explicit gap features (~.08), (2) 20 ms query jitter (~.04), (3) crops instead of whole sentences
(~.05 + mismatch risk on the holdout), (4) DistilBERT + LibriSpeech pretraining (~.03, their numbers).
Watcher restarted (scratchpad/watch_handoff.sh); nonlinear_wo at 11/18 of the 16x stage on 14 Nov 09:50 UTC.

## 2026-11-16 chain 3 RESULT (hitcorr, lambda .25, seeds 41-50): COLLAPSED
Waiter had died silently between 14 and 15 Nov (cause unknown; agent has Linger=no); GPU idle 7.5 h; relaunched 15 Nov
18:23 UTC; phase 1 95 min, phase 2 19.4 h (cache appends grow 44 -> 95 min each); DIVCHAIN2_DONE 16 Nov 15:22 UTC.
Server busy afterwards (tomita) -> user: no eval on the server. Checkpoints copied to server_runs/divd2/, exported
locally on CPU (analysis/cache/auto_local/), analysis/eval_divchain3.py on the 4697 unseen val+test rows (log eval3.log):
  group                 mean Delta  rho main  pairwise rho  group ens  portfolio E[max]  P(>+.10)
  plain seeds 21-24        .022       .72        .69          .689        +.028           .054
  chain 1 (soft top-10)    .135       .48        .49          .629        +.001           .023
  chain 3 (hitcorr)        .386       .07        .03          .607        -.000           .023
Chain 3 singles .11-.46 (chance .20; four below chance, rho negative). Server metrics agree (p2_s41 val_sentstart
.34-.35 vs .61-.67 plain) while val CE moved only 3.94 -> 4.06-4.20: the model pushes the true word just out of the
top 10 at almost no CE cost. Design flaw: linear term rewards anti-correlation without floor, and the CE-based price
(c1 .303 per nat) does not price top-10 hits. Decorrelation target reached and overshot; accuracy cost ~18x budget.
=> plain seeds remain the best portfolio; disagreement training as designed (both chains) lost.
