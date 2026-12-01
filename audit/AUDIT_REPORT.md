# Independent audit: LibriBrain 2026 word-decoding pipeline

Scope: `/home/rumo/Work/python/competitions/libribrain2026`, focused on information leaks and
correctness bugs that would make validation numbers dishonest or fail to transfer to the competition
holdout. All checks below are my own scripts in `audit/`, run read-only against `lb/`, `data/index/`,
`checks.py`, `configs/`, `kaggle/` (none modified). One file was downloaded for two of the checks:
`audit/dl/sub-0_ses-1_task-MOCHATIMIT_run-1_..._meg.h5` (408.6 MB, well under the 500MB/2GB budget).
Every script was run under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`.

Each finding gives: severity, what's wrong, evidence (script + numbers), minimal fix, and whether it
is measured or only suspected.

---

## Findings, ranked by severity

### 1. [CRITICAL, historical] The quoted "earlier GPU smoke" numbers (0.52 / 0.27 / 0.30) were produced by selecting the best-scoring calibration tau *on the validation set itself*, not the pre-registered tau=0 — current code no longer does this, but the headline numbers framing this whole investigation are stale and inflated.

- **Evidence:** `audit/01_val_score_tau_selection.py` / `.log`. `lb/train.py` (current) fixes
  `select_tau` from cfg (default 0.0) and asserts `select_tau in (0.0, 0.5, 1.0)` — never a max. I
  recomputed, from the *already-saved* `metrics.jsonl`/`best.pt` of every run under `runs/` and
  `kaggle_runs/`, what the current fixed-tau0 formula would give vs. what was actually stored as
  `val_score` at the time. Every local CPU smoke run (`runs/smoke_local_*`, 17 runs) is consistent
  with the current fixed-tau logic. **Only `kaggle_runs/gpu_smoke/{A0,A1}`** — the run whose numbers
  are quoted in this audit's own brief ("val sentence-mode BAcc@10 = 0.52, isolated-word mode 0.27,
  linear A0 0.30") — disagrees at every single eval point:
  - A1, step 3000 (the checkpoint saved as `best.pt`): stored `val_score = 0.5243`, which equals
    `val_sentence/tau1.0/bacc10` exactly (0.5243), **not** `val_sentence/tau0.0/bacc10 = 0.4602`
    (the number the current, intended scoring convention would report) — a **+0.064 absolute / 14%
    relative** inflation.
  - A0, step 3000: stored `val_score = 0.2987` = `tau0.5` value; `tau0.0 = 0.2808` (+0.018 absolute).
  - At every one of the 6 logged steps for both A0 and A1, `val_score` equals `max(tau0, tau0.5,
    tau1.0)` for that step, never the fixed tau0 column — i.e. this run's code (an older snapshot,
    consistent with the brief's own note "old loss") picked the best-looking recalibration *after
    seeing validation performance*, then reported that as "the" number. PLAN.md's own text states
    the correct protocol explicitly ("select_tau is fixed in advance ... never a max over taus"),
    which is strong indirect evidence this was a known, now-fixed mistake.
  - The word-mode "0.27" figure is in the same ballpark as `max(tau0,tau0.5,tau1.0)` at an
    *earlier* checkpoint (step 1000: 0.2751) rather than the final one (step 3000: 0.2862 max,
    0.2477 at tau0) — consistent with the same kind of post-hoc best-of-grid reporting, though I
    could not pin the exact step/tau combination used for that specific figure.
- **Status:** the *current* `lb/train.py` is clean on this axis (verified structurally and via the
  `ctrl_timing` runs, which do show `val_score == tau0.0` exactly at every step). This is reported as
  critical because the task brief's own framing of "is the 0.52 real" is itself partly answered by
  "the 0.52 was never an honest tau0 number to begin with" — recompute from the *same* checkpoint,
  tau0 gives 0.46, not 0.52.
- **Minimal fix:** none needed in current code; when citing the gpu_smoke run going forward, cite
  `val_sentence/tau0.0/bacc10` (0.460 for A1, 0.281 for A0), not the `val_score` field stored in that
  particular artifact.

### 2. [CRITICAL, measured] A matched zero-MEG control (already on disk) shows ~36% of the sentence-mode "signal" over chance comes from onset timing/crop structure alone, not brain decoding.

- **Evidence:** `audit/02_zero_meg_control_analysis.py` / `.log`, reading
  `kaggle_runs/ctrl_timing/{A1_meg,A1_zero_meg}/metrics.jsonl` — a genuinely matched pair (identical
  arch/alpha/beta/steps/sessions/seed, differing only in `cfg.zero_meg`, and already using the
  *current*, non-buggy tau-selection code — confirmed via finding #1's method, `val_score == tau0.0`
  exactly at every step for both arms). At the matched step 3000:
  - `val_sentence/tau0.0/bacc10`: real-MEG = **0.4090**, zero_meg = **0.2750**, chance = 0.20.
  - `zero_meg` recovers **(0.2750-0.20)/(0.4090-0.20) = 35.9%** of the real-MEG lift over chance,
    using only query onset times / crop length / query count — the MEG tensor is literally all
    zeros.
  - Sanity check built into the same script: `val_word` (isolated single-word mode) for zero_meg is
    **exactly** 0.2000 at every one of the 6 logged steps — expected, because every isolated-word
    example collapses to an *identical* input (x=0, single query at relative time 0, fixed 1s
    window), so the model becomes a constant classifier, whose balanced top-10 accuracy over 50
    classes is exactly 10/50 by construction. The real-MEG arm's `val_word` is *not* pegged at
    chance and rises monotonically (0.207→0.250), proving the harness isn't just broken — it reports
    chance only when there is genuinely nothing to use.
  - Mechanism (read from `lb/model.py`): `ViT1D.forward` concatenates **all** patch tokens and
    **all** query tokens into one bidirectional transformer with no causal mask. With x=0 every
    patch token is identical regardless of content, but query tokens still differ in (a) how many
    of them there are, (b) their relative times via `TimeEmbed`, and (c) the total valid length `N`
    the padding mask exposes — all of which correlate with word identity (word duration, sentence
    position, sentence length) independent of any MEG signal.
- **Caveat:** single seed, 3000-step smoke budget (not converged, not replicated). The *qualitative*
  finding (sentence mode has a non-brain, timing-only confound that word mode does not) is robust to
  this; the *exact* 36% figure is not something I'd quote as a converged estimate.
- **Minimal fix:** none purely in code — this is a property of the task/architecture, not a bug.
  Report sentence-mode numbers alongside the zero_meg control baseline (not just chance), or subtract
  it, when claiming "how much is brain decoding." Consider a causal/windowed-attention variant to
  bound how much of the score requires full-crop timing access.

### 3. [MEDIUM, measured] "Sentence mode" eval chunks mostly do not look like holdout sentences — for Sherlock (the majority corpus), most "sentence mode" eval items are arbitrary 8-9-word windows cut from much longer continuous narration, not genuine short sentences.

- **Evidence:** `audit/10_sentence_mode_representativeness.py` / `.log`, using `lb.data.eval_units`
  (real production code) against the real index + the local holdout npz for ground truth:
  - Words per train/val/test "unit" (the thing `eval_units`/`TrainCrops` treat as a sentence):
    Sherlock median **12**, mean **14.6**, p90 **29**, max **101**; **65.8%** of Sherlock units have
    >8 words. TIMIT median 8 (49.9% >8), MOCHATIMIT median 7 (27.6% >8), TheMoth median 6 (32.4%
    >8).
  - The actual holdout: 156 sentences, median **5** words, max **9** (matches PLAN.md).
  - `eval_units(..., mode="sentence", max_words=8)` on val/test: **44.6% (val) / 38.2% (test)** of
    the resulting "sentence" eval items are **mid-unit continuation chunks** (the 2nd, 3rd, ...
    8-word slice of a longer unit), not starting at a genuine sentence/utterance boundary. Only
    55.4%/61.8% start at a true boundary.
  - `TrainCrops` (training) samples the same way (`max_words=9`, a uniformly random *span* within
    the unit, not anchored to the unit start), so the model is trained predominantly on arbitrary
    mid-narrative windows for Sherlock, consistent with what it's evaluated on in val/test — but
    neither matches the holdout's genuine, complete, short sentences.
- **Why this matters:** the headline "sentence mode helps a lot" result is measured mostly on a
  structurally different task (predict a word using up to 8 words of arbitrary narrative context,
  often with no true sentence start/end) than what the holdout will actually present (always a
  complete natural sentence, ≤9 words). This is a plausible reason the val_sentence number might not
  predict holdout performance well, in either direction. This is **not** a label leak; it is a
  representativeness gap between the proxy metric and the target.
- **Measured separately:** the MAX_T=6s crop cap (which would drop tail queries and trip the
  `evaluate()` per-corpus-breakdown fallback to `"all"`, see `lb/train.py` `evaluate()`) is rarely hit
  in val/test sentence mode today: 1/1817 items in val, 0/1798 in test exceed 6s.
- **Minimal fix:** for TIMIT/MOCHATIMIT and the holdout-comparable slices, this is already about as
  good as it gets (their native "utterance" units are already short). For Sherlock/TheMoth, consider
  either (a) reporting val_sentence broken out by "starts at true unit boundary" vs "continuation
  chunk" (free: the alignment info already exists at eval_units call time), or (b) constructing a true
  short-sentence val/test slice for Sherlock/TheMoth from sentence-boundary markers if available, to
  get something more comparable to the actual holdout structure.

### 4. [MEDIUM, latent/dormant] `load_holdout`'s sentence path truncates MEG to MAX_T but never drops the queries that fall beyond it — unlike the internal train/val/test path, which does.

- **Evidence:** `audit/08_maxT_truncation_latent_bug.py` / `.log` (synthetic, known-answer
  construction) + `audit/06_holdout_order_independent.py` / `.log` (confirms this is currently
  dormant on the real data).
  - `lb/data.make_example` (used by `TrainCrops`/`EvalSet`, i.e. every internal train/val/test
    number) does `keep = q < (b-a)/SFREQ - 0.05` and **drops** any query past the (possibly
    MAX_T=6.0s-capped) crop end.
  - `lb/data.load_holdout`, sentence source, does `x = ...[:, :MAX_T]` (truncates MEG) but keeps
    `q = on[i, m[i]]` **unfiltered** — every valid word's onset is kept as a query regardless of
    whether it falls inside the truncated window.
  - Synthetic demonstration: an 8s crop with queries at [0.5s, 2.0s, 7.5s] against MAX_T=6.0s —
    `make_example` keeps 2/3 queries (correctly drops the 7.5s one); the holdout-style code path
    keeps all 3/3, and a real forward pass through `ViT1D` happily returns a finite, well-formed
    logit row for the 7.5s query with zero error or warning — it would be written straight into
    `submission_deep.csv` as an ordinary prediction.
  - `audit/06` independently confirms the current subj00 holdout never triggers this: max sentence
    duration is 4.12s < MAX_T=6.0s with 3.55s of margin, so no wrong predictions result *today*.
- **Minimal fix (in `lb/data.load_holdout`, not applied — read-only per instructions):** after
  computing `x = x[:, :MAX_T]`, also filter `q` (and correspondingly the output row bookkeeping) the
  same way `make_example` does, or assert at load time that no sentence exceeds MAX_T so a future
  change in holdout duration or MAX_T fails loudly instead of silently scoring ungrounded queries.

### 5. [MEDIUM, measured] Holdout scaling pools robust stats across all 156 sentence clips (and separately across all 92 word epochs) rather than per clip or per session — a measurable, non-negligible deviation from PLAN.md's own stated normalisation policy, with unverified effect on holdout accuracy.

- **Evidence:** `audit/07_holdout_scale_comparison.py` / `.log`, using only local
  `data/holdout/*.npz` + the local Sherlock1 ses-10 h5.
  - `load_holdout` computes **one** per-channel median/MAD for the *sentence* source by
    concatenating all 156 clips' valid samples together, and a **separate, independently pooled**
    one for the *word* source (92 epochs) — not per-clip, not per-session.
  - PLAN.md states: "Normalise per window or per recording with robust stats, never with
    whole-session std (drift inflates it ~2.5x)." Pooling across 156 discontiguous short clips is
    closer to the "whole-session" regime the plan warns against than to "per recording."
  - If each clip's own (per-clip) robust stats had been used instead, the resulting normalised value
    (at a fixed raw signal level) would shift by a median of 0.20 and up to 2.28 pooled-MAD units in
    the worst (short) clip/channel; MAD itself would differ by a mean of 12.8%, up to 180% in the
    worst case (short sentence 144, channel 157).
  - Sanity check: the holdout's pooled sigma is nonetheless the right order of magnitude vs. a real
    training session's per-session sigma (median ratio 1.009, range 0.73-1.42x across channels) — so
    this is not the catastrophic ~2.5x drift-type mismatch PLAN.md warns about, just a measurable,
    directionally-unverified deviation from the stated per-recording policy.
- **Status:** I did not (cannot, without labels) determine whether pooled vs. per-clip scaling helps
  or hurts actual holdout accuracy — flagging as a methodology inconsistency with a measured, not
  negligible, magnitude.
- **Minimal fix:** either switch holdout scaling to per-clip (consistent with PLAN.md's stated
  policy and directly comparable to a single "recording"), or explicitly re-justify pooling (e.g. if
  per-clip estimates are too noisy for short clips) and verify the choice doesn't hurt the public
  leaderboard score once feedback is available.

### 6. [LOW, measured] Per-session robust-scale statistics for TIMIT/MOCHATIMIT sessions are computed over the whole continuous recording, including the samples that belong to held-out val/test utterances — a real but numerically tiny leak.

- **Evidence:** `audit/04_scale_zone_leak_magnitude.py` / `.log`, using the one downloaded
  MOCHATIMIT h5 (ses-1, which has 53 exclusion zones).
  - `lb/data.convert_h5` computes med/MAD from the entire session via `robust_scale_params`, with no
    awareness of `index.json`'s per-session exclusion zones — so a training crop's normalisation
    constants are, technically, a function of statistics that include held-out text's MEG samples.
  - Measured on real data: **15.7%** of this session's samples fall inside a zone. Recomputing
    median/MAD with all zone samples excluded changes the result by only **0.007-0.008 sigma**
    (mean), max **0.03 sigma** in the worst channel; MAD itself changes by a mean of **0.33%**, max
    **1.5%**. I.e. the leak exists in principle but the magnitude is two orders of magnitude below
    anything that would plausibly move a balanced-accuracy number.
  - Scoped correctly: Sherlock/TheMoth sessions have **no** zones at all (their val/test are whole
    dedicated sessions, never mixed with train data in the same file) — this issue is specific to
    the 14+4=18 TIMIT/MOCHATIMIT training sessions.
- **Minimal fix (not applied):** compute `robust_scale_params` excluding zone samples in
  `convert_h5` for sessions that have zones (trivial given the zones are already computed by
  `build_index.py` before `convert_h5` runs). Given the measured magnitude, this is a correctness
  nicety rather than something likely to be moving the reported numbers.

### 7. [LOW] Best-checkpoint selection is a max over several logged eval steps on the same validation set — the ordinary multiple-comparisons optimism of early stopping, not a bug, likely small here given n≈4108.

- **Evidence:** `audit/01_val_score_tau_selection.py` shows GPU runs log 6 eval points (every 500 of
  3000 steps) and `run()` keeps `best.pt` = the step with the highest `val_score`. `val_sentence/n =
  4108` for the ctrl_timing/gpu_smoke configuration, so the standard error of a ~0.3-0.5 proportion
  at that n is roughly 0.7-0.8 points; picking the best of 6 noisy draws from a roughly monotonically
  improving + plateauing curve is unlikely to add much beyond ~1 point of optimism here, far smaller
  than findings #1-#2. Flagged for completeness since it is a textbook source of inflation the project
  should be aware it is paying, not because the measured magnitude looks large.
- **Not independently re-measured beyond what's shown above** (would need a repeated-eval / bootstrap
  study I did not run, given no GPU access and the explicit no-GPU-jobs rule).

---

## Checked and found clean (with evidence)

| # | Check | Script | Result |
|---|---|---|---|
| A | TrainCrops never samples a crop overlapping a TIMIT/MOCHATIMIT val/test exclusion zone | `audit/03_zone_overlap_empirical.py/.log` | 0 overlaps in 200,000 real `TrainCrops` draws (checked independently of `Index.in_zone`, against the raw zone list). Positive control: with the guard forcibly disabled, 149/20,425 at-risk draws (0.73%) *do* overlap — proving the check is sensitive, not vacuous. |
| B | h5 "times" axis matches the sample-index/SFREQ assumption `lb/data.py` relies on everywhere (onset -> sample conversion) | `audit/05_h5_time_base.py/.log` | Checked on 2 sessions from 2 different corpora (Sherlock1 ses-10 local, MOCHATIMIT ses-1 downloaded): `times[0]==0`, `times == arange(n)/SFREQ` exactly in both. Event `timemeg` ranges fall well inside each recording. Sample of 2/162 sessions, not exhaustive. |
| C | No cross-corpus TIMIT↔MOCHATIMIT text-hash leak (same sentence text landing in different splits because the two corpora transcribe it differently) | `audit/09_text_leak_independent.py/.log` | 412 sentence texts are shared verbatim between TIMIT and MOCHATIMIT (both under strict and a looser "fuzzy" normalisation); **0** of them get different splits in the two corpora. |
| D | Sherlock1/TheMoth val+test text vs. **all** training sessions across **all** tasks (not just same-task) | `audit/09_text_leak_independent.py/.log` | 6-gram overlap 0.76-0.78% (Sherlock1 val/test), 0.06-0.19% (TheMoth val/test); verbatim-sentence counts 1/192, 2/167, 0/170, 0/189 — matches the existing `text_overlap.log` claims, independently re-derived. |
| E | `load_holdout` row count/order/onset values match pnpl's canonical `LibriBrainCompetitionHoldout` | `audit/06_holdout_order_independent.py/.log` | 960/960 rows match pnpl row-for-row (source, epoch, word, onset), independently re-derived straight from the raw npz arrays (not via `checks.py`). Max onset diff 0. |
| F | Holdout MEG channel order matches training channel order | `audit/12_channel_order_consistency.py/.log` | Novel physical-signal check: MEGIN/Elekta layout repeats mag,grad,grad every 3 channels with systematically different raw amplitude; grad/mag MAD ratio is ~20x in both train (20.2, 20.0 across 2 corpora) and holdout (21.2); per-channel log-MAD correlation between train and holdout across the 102 individual magnetometer positions is **0.974**. Channel order is aligned. |
| G | `weighted_loss` / `freq_weights` implement exactly the stated formulas | `audit/11_loss_hand_derived.py/.log` | Fully hand-computed (not algebraically-derived-then-cross-checked) toy cases with exact fractions (log 3, log 1.5, etc.) match to 1e-4; per-class weighting multiplies exactly the intended example; `freq_weights` matches by-hand arithmetic for two beta values. |
| H | `trainsub` eval set is genuinely train-only | `audit/10_sentence_mode_representativeness.py/.log` | All 300 sampled trainsub units have `unit_split==0`. |
| I | Duplicate / overlapping word events in the index | `audit/13_duplicate_overlapping_words.py/.log` | Negligible: 4 identical-onset pairs, 74 overlapping intervals (0.0095% of 780,212 rows, median overlap 30ms — consistent with ordinary forced-alignment imprecision), 1 exact full-duplicate row in the entire dataset. |

---

## What I did not (and could not) do

- Did not run any GPU training or touch Kaggle, per the rules.
- Did not verify the h5 time-base or channel order for all 162 sessions, only 2 (one Sherlock, one
  MOCHATIMIT) plus the locally-cached ones — a session-specific clock bug elsewhere would not be
  caught by this sample.
- Did not quantify the effect of findings #3/#5 on actual holdout accuracy (would need real holdout
  labels, which are hidden by design).
- Did not replicate the zero_meg control across seeds or to convergence (single 3000-step smoke run);
  the qualitative conclusion (timing confound exists and is sentence-mode-specific) is robust to this,
  the exact 36% figure is not a converged estimate.

## Downloads used

One file, 408.6 MB (`MOCHATIMIT/.../sub-0_ses-1_..._meg.h5`), stored at `audit/dl/`. Total well under
the ~2GB budget.
