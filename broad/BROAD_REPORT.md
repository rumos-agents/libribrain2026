# Broad subjects (sub-1..32) as extra training data: patch report

The patch is `broad.patch`, made with `diff -ruN` against `lb_orig_snapshot/`. That snapshot is the original
`lb/` as it stood at 00:42 on 2026-10-05, which already includes the user's `mix` sampler, bf16 and val-loss
edits; the md5 sums are in `lb_orig_snapshot.md5`. To apply it, run this from the project root:

    patch -p1 --dry-run < ../libribrain2026_broad/broad.patch && patch -p1 < ../libribrain2026_broad/broad.patch

It adds the new file `lb/broad.py`, small hooks in the 6 existing `lb/*.py` files (246 changed lines), and
the scripts in `tests_broad/`. A dry run against the current original applied cleanly, and the patched tree
was identical to this copy's `lb/`.

## What changed
- **`common.py`**
  - `session_id`, `h5_relpath` and `events_relpath` take `subject="0"`. With subject 0 they return exactly
    what they returned before.
  - Broad h5 files are found in `serialised/` for sub-1..12, and in `serialised_competition/` for the rest:
    `desc-firsthalf` for sub-13..22 and `desc-firstquarter` for sub-23..32.
  - New `repo_of()`: broad subjects are in pnpl/LibriBrain2.
  - Broad session ids look like `sub-N_Sherlock1_ses-S_run-1`.
- **`broad.py`** (new) contains:
  - the session list;
  - the config parsing (`broad`, `broad_subjects`);
  - `select_broad`;
  - the eval filter `eval_unit_mask`;
  - the per-subject inventory log `summary`.
- **`build_index.build(..., broad_subjects=None)`**
  - Broad event files are appended after all sub-0 files, as partition "train" with no zones.
  - Vocabulary and `train_counts` are counted on sub-0 words only.
  - In `index.json`, only broad sessions get a `"subject"` key. Readers use `s.get("subject", "0")`, so
    `index.json` stays byte-identical when broad data is off.
- **`data.py`**
  - The download helpers pass the subject.
  - `Index` gains:
    - `sess_subj`: the subject number of each session;
    - `eval_ok`: an eval filter that keeps only sub-0 units, minus the sub-0 (task, ses) texts that a
      *loaded* broad session also covers;
    - `eval_excluded`.
  - `eval_units` uses `eval_ok`.
  - `TrainCrops`, `EvalSet` and `load_holdout` put `subj` into every example; the holdout gets `subj=0`.
  - `collate` returns `subj` as a (B,) long tensor.
  - Sampling: `TrainCrops.broad_weight` is a class attribute (default None) and `_unit(rng)` draws the unit.
    - None leaves the draw exactly as it was: uniform over train units, so broad data gets its unit share.
    - A number is the probability of drawing a broad unit. Two index pools are built lazily per worker, so
      this costs nothing measurable.
- **`model.py`**: `subject_embed` can be `none`, `binary` or `per_subject`.
  - `ViT1D` adds one learned vector (std 0.02) to every patch token and every query token. It is created
    last, so with `none` there are no extra parameters and no change to the RNG.
  - `LinearWindow` (A0) gets a zero-initialised per-subject output bias.
- **`train.py`**: three changes.
  - A log line for subjects.
  - `train_dl.dataset.broad_weight = cfg.get("broad_weight")`, set before the workers start.
  - `best` now starts at `-inf` instead of -1. When broad ses-11 data is on, the val set can be empty, and
    without this no `best.pt` is written and the holdout prediction crashes. When a val set exists nothing
    changes, because scores are always ≥ 0.
- **`kernel_main.py`**
  - Fetches the broad events and builds the index with `broad_subjects`.
  - Selects `select_sessions(sub-0 sessions) + broad.select_broad(...)`. A list-valued `sessions` can name
    broad session ids.
  - Logs the broad inventory and the number of val and test units left after the eval filter.

**Config keys**

| Key | Default | Meaning |
|---|---|---|
| `broad` | false | Include broad sessions |
| `broad_subjects` | all except sub-29 | Which broad subjects to use |
| `broad_weight` | None | Fraction of training crops drawn from broad data; None means proportional to train units |
| `subject_embed` | `"none"` | `none`, `binary` or `per_subject` |

## Tests

The logs are in `logs/`. `tests_broad/test_broad.py` is a known-answer test and passes.

**Broad data off**
- Rebuilding the index gives 780,212 words.
- All 8 npz arrays are equal in dtype and values, and both `index.npz` and `index.json` (95,621 B) are
  byte-identical to `data/index`.

**Broad data on (all 32 subjects)**
- Adds 224,060 event words in 64 sessions, all split 0.
- The sub-0 rows, sessions, vocab (2001), `train_counts` and zones are identical to the broad-off build.
- 16.4% of broad tokens map to `<rare>`, against 12.8% for sub-0.
- After the eval filter, with full sub-0 data:
  - val drops from 1007 to 809 units;
  - test drops from 1112 to 940 units;
  - no Sherlock1 ses-11 or ses-12 items remain;
  - broad units are never evaluated.
- The trainsub eval items are identical with and without broad data.

**Model**
- `none`: identical to the unmodified model.
  - A1: 887,697 parameters in both.
  - A0: 15,309,651 parameters in both.
  - With the same seed the state_dicts are equal, and the forward pass is bit-identical in eval mode and in
    train mode with dropout.
- `binary` and `per_subject`: changing sub-0 to sub-5 changes all 11 queries (minimum |Δlogit| 0.16–0.59).
  - Sub-5 vs sub-9 is identical under `binary` and different under `per_subject`, as it should be.
  - The gradient reaches the rows that were used and is exactly 0 on unused rows.
  - The encoder input differs by exactly emb[7] − emb[0] on all 98 tokens (patches and queries).

**Sampler**
- With `broad_weight` 0, 0.25 and 0.8, the measured broad shares are 0.000, 0.256 and 0.811 (n=1000).
- With 2 DataLoader workers and weight 0.8 the share is 0.818 (n=800).
- Speed is 0.31–0.36 ms per crop in every mode, including None.
- The sampler is time-seeded, so these shares vary a little from run to run.
- Broad memmaps get their own robust scaling: per-channel median within ±0.07, MAD-sigma 0.93–1.07.

**Existing checks and smoke runs**
- `checks.py` passes in the copy. This uses the user's current version including `check_sampler`; only
  `ROOT` was changed, and that change is not in the patch.
- Local smoke runs went end to end through `lb.kernel_main` on CPU (d 64, depth 2, 30 steps). All three
  configs are in `configs/` and every arm wrote a 960-row holdout CSV:
  - `smoke_broad_off`;
  - `smoke_broad_ses12`: sub-0 Sherlock1 ses-10 and ses-11 plus sub-13 and sub-23 ses-12, with three arms:
    ViT binary with `broad_weight` 0.3, ViT `per_subject`, and A0 binary;
  - `smoke_broad_ses11`: adds sub-1 and sub-23 ses-11. Val drops from 198 to 0 units; the run trains, keeps
    the checkpoint and writes the CSV.
- The smoke BAcc values say nothing about quality; they come from 30 steps.

## Data inventory (pnpl/LibriBrain2 Sherlock1)

| Group | Recordings | Per subject (2 sessions) | Words |
|---|---|---|---|
| sub-1..12 | full | ~0.81 h | 84,036 (7,003 each) |
| sub-13..22 | first half | ~0.40 h | 35,958 |
| sub-23..32 | first quarter | ~0.20 h | 16,832 |
| All 32 subjects | | 15.75 h total | 136,826 inside the recordings |
| Default (31 subjects, no sub-29) | | ~15.55 h total | ~135,200 |

- Word rate is 2.3–2.5 words/s in every subject.
- Recording lengths are exact for the 6 downloaded sessions and estimated from the HF file size for the rest.
- With full sub-0 data, broad units are 11.0% of train units. That is the default crop share; by hours it
  would be about 15%.
- Downloads used here were about 1.07 GB: the 64 event files (85 MB) and 5 h5 files.

## Surprises
- **sub-29's event times are broken.** Sorted by time, its words form ~700 sentence blocks for ~200
  sentences; every other subject has exactly one block per sentence. Its sentences overlap in time, and its
  onset offset against sub-0 jumps by up to 14 s between sentences.
  - The MEG check is mixed: its own onsets give a clearer evoked response (S 1.78) than a smooth clock (1.22).
  - Overlapping sentences can't happen with a single audio stream, so sub-29 is left out by default
    (`broad.SUSPECT`). It is only used if listed explicitly in `broad_subjects`.
- **sub-29, 31 and 32 are 6 words short.** Their event files lack the closing "end of book two chapter
  four/five" (3421/3570 words vs 3427/3576). Apart from that, every subject's word sequence is identical to
  sub-0's in file order.
- **Run numbers differ.** sub-0's Sherlock1 ses-11/12 are run-2; the broad ones are run-1. The eval filter
  matches on (task, ses), not on run.
- **Clocks look fine.** Truncated h5 files are the first 0.5 or 0.25 of the original. They have
  `times[0]=0`, and their attributes include `competition_subset_original_n_times`, so the event times apply
  unchanged.
  - Shifting the onsets and measuring the evoked response peaks at +0.05 to +0.35 s for both sub-0 and broad
    sessions (that statistic has a positive bias). There is no offset on the scale of seconds.
  - Each subject's onsets are offset from sub-0's by −19 to +30 s, which is expected because every subject
    has their own recording clock.
- **Val loses all Sherlock long-form data when broad is on.** The ses-11 units are excluded, so what remains
  is TheMoth 29 plus the TIMIT/MOCHA text splits. Keep this in mind when comparing val scores between
  broad-on and broad-off arms: they are not on the same val set.
- **`train words` / `word_epochs` now include broad words** when broad is on (user's `train.py` counts all
  split-0 words).
- **Kaggle cost.** The 62 default sessions are about 17 GB float32 (~8.6 GB fp16), which adds roughly
  4 minutes of download at the measured 78 MB/s.
