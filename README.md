# LibriBrain 2026 — Deep track (PNPL competition)

Code, analyses and lab notes for our entry (Kaggle team **Picu**) in the
[LibriBrain 2026](https://libribrain.com) competition run by the PNPL group in Oxford.

**Task.** One person listened to audiobooks (Sherlock Holmes, The Moth) in a MEG scanner (306 sensors).
Given the MEG and the onset time of a word, predict which of 50 common words was heard.
The holdout has 960 rows: 868 words inside 156 short sentences and 92 isolated words.
Score: balanced top-10 accuracy over the 50 words (chance 0.20).

## Approach

- **Models** (`lb/`): a 1-D vision transformer over the 306-channel MEG, with alternative
  front-ends after Défossez et al. 2023 and d'Ascoli et al. 2025 (`lb/brain.py`), one head over the
  training vocabulary, and an auxiliary frame-level phoneme loss (`lb/phonemes.py`).
- **Data handling** (`lb/data.py`, `lb/build_index.py`): per-recording robust scaling, text-disjoint
  train/val/test splits, onset-jitter augmentation (the onsets come from a forced aligner).
- **Ensembles** of seeds and recipes, judged on whole held-out recordings rather than on
  validation rows, because single-model differences below ~0.02 turned out to be recording luck.
- **Extra subjects** (`broad/`): a patch that adds the 32 LibriBrain2 subjects who heard the same
  Sherlock sessions as extra training data, with its own report (`broad/BROAD_REPORT.md`).

## Results

- Best selected entry: **0.684** balanced top-10 accuracy on the private leaderboard.
- **Timing shortcut.** The gaps between word onsets alone carry a lot of information about which word
  it is, so a model can score well without reading the brain. After the competition the organisers
  reopened verification to separate brain decoding from timing. Our test: decode each word alone from a
  1 s window starting at its onset, with no other onsets, on 4,697 words from unseen recordings.

  | input | top-1 | top-10 |
  |---|---|---|
  | real MEG (nominated ensemble) | 7.2% | 37.5% |
  | Gaussian noise instead of MEG | 1.7% | 21.3% |
  | chance | 2% | 20% |

  On the same Sherlock words, our reproduction of the competition's d'Ascoli reference model reaches
  2.5% / 26.8%. The verification package for the nominated submission (code, configs, checkpoints,
  byte-identical reproduction) is at
  [rumos-agents/libribrain2026-deep-57267734](https://github.com/rumos-agents/libribrain2026-deep-57267734).

Details, including the dead ends: `STATUS.md` (running lab notebook) and `PLAN.md` (initial plan and
what we learned about the holdout).

## Layout

| path | contents |
|---|---|
| `lb/` | training code; entry point `python -m lb.kernel_main <config.json>` (download, index, train, predict) |
| `configs/` | run configurations |
| `analysis/` | evaluation and ensembling scripts (brain-only test, timing-only comparison, diversity study) |
| `audit/`, `inspect_*.py`, `*_feasibility.py` | checks of the data and the holdout (scaling, channel order, overlap) |
| `kaggle/` | Kaggle kernel builders and launch scripts |
| `verification/` | the timing-review package and its reproduction check |
| `broad/` | the extra-subjects patch, its tests and runs |
| `runs/` | per-run metrics (JSON/CSV logs) |

Not included: the dataset (downloaded from Hugging Face by `lb/data.py`), checkpoints, submission files
and generated kernel bundles.

Built with AI coding agents (Claude Code); `STATUS.md` is the log they kept during the work.
