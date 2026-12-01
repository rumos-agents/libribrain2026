# d'Ascoli et al. 2025 reference model on LibriBrain100: Kaggle script

This runs the organisers' reference model ("Towards decoding individual words from
non-invasive brain recordings", d'Ascoli et al., Nat. Neurosci. 2025) on its **default
LibriBrain100 split**, so we can compare it with our own pipeline. The source is
https://github.com/neural-processing-lab/dascoli-word-decoding @ `e1262ee`
(2026-07-01, "Update default experiment").

| Split | Data |
|---|---|
| train | sub-0 Sherlock1 sessions 1-10, run 1 |
| val   | sub-0 Sherlock1 session 11, run 2 |
| test  | sub-0 Sherlock1 session 12, run 2 |

The model is SimpleConvTimeAgg (500 subject slots) followed by a 16-layer, 16-head
x-transformers encoder at dim 1024. It is trained with a SigLIP loss against `t5-large`
word embeddings (encoder layer 0.5, non-contextual). The input is MEG at 50 Hz,
0.1-40 Hz, RobustScaler, clamp 5, in 3 s windows from word onset. Training uses
batch 128, AdamW at lr 1e-4 with cosine decay, at most 50 epochs, and early stopping
with patience 10 on `val_retrieval_acc10_vocab=libribrain50_macro_0`.

**Parameter count (measured): about 610 M.** The parts are SimpleConv 408 M, the
transformer about 200 M (dim 1024), and the rest. The 500 subject slots account for
most of SimpleConv: ChannelMerger heads are 500×270×2048 and SubjectLayers are
500×512×512. Each checkpoint, holding weights and Adam state, is about
**7.3 GB**. Lightning writes `last.ckpt` every epoch and `best.ckpt` whenever
the val score improves.

## Files

| File | What it is |
|---|---|
| `run.py` | The Kaggle script (single file, about 480 kB). It is **generated**; do not edit it by hand. |
| `kernel-metadata.json` | `rumoschilling/libribrain-dascoli-ref`, script, private, GPU (T4), internet |
| `src/run_template.py` | Source of `run.py`. The `@@CODE_ZIP_B64@@` placeholder receives the repo code. |
| `src/build_run.py` | `python src/build_run.py <patched clone>` zips `sentence_decoding/`, `neuralset/neuralset/` and `neuraltrain/neuraltrain/` (without `test_*.py`) and writes `run.py`. |
| `patches/apply_patches.py` | The exact-replacement compatibility patches applied to the clone (listed below). |
| `patches/repo_patches.diff` | `git diff` of the patched clone, also embedded in the zip as `PATCHES.diff` |
| `smoke.sh`, `smoke_test.log` | The local CPU smoke test and its log (see below) |
| `smoke_work/` | Smoke data, caches, outputs, earlier failed attempts, `bench_loader.py`. About 4.4 GB, including a 3 GB t5-large HF cache; safe to delete. |
| `smoke_work/repo/` | The patched clone (`e1262ee` + `patches/apply_patches.py`) that `build_run.py` embeds. |
| `.venv/` | Local Python 3.14 venv used for the smoke test (1.8 GB) |

To rebuild after changing the template:

```bash
.venv/bin/python patches/apply_patches.py <clone>   # idempotent
.venv/bin/python src/build_run.py <clone>
```

## What `run.py` does

1. It tees stdout and stderr to `/kaggle/working/ref_log.txt` and prints the GPU and free disk space.
2. It runs `pip install` with the pinned versions below. A constraints file pins the
   **installed** `torch`, `torchvision` and `torchaudio`, so Kaggle's CUDA torch is never
   replaced. If the pinned set fails to resolve, it retries without the version pins (torch is still constrained).
3. It extracts the embedded repo code to `/kaggle/temp/dascoli` and puts it on `sys.path`. It sets
   `SAVEPATH=/kaggle/temp/runs`, `DATAPATH=/kaggle/temp/data` and
   `LIBRIBRAIN100_PATH=/kaggle/temp/libribrain100`. If `/kaggle/temp` is not writable, it falls back to `/tmp/dascoli_temp`.
4. It builds the config the same way `run_grid` does. The base is `sentence_decoding.grids.libribrain100.updated_config`
   with the grid's single `data.query`, and the job folder name comes from the same `ConfDict(...).to_uid()`. It then
   applies the infra-only overrides listed below and runs the body of `Experiment.run` in-process:
   `setup_run()` (pnpl downloads the 12 Sherlock1 runs, MEG preprocessing, T5 embeddings, loaders), then
   `fit()`, then `trainer.test(ckpt_path="best")`.
5. As an extra step, it runs `trainer.validate(ckpt_path="best")`. The repo's `TestRetrieval` callback then
   rewrites `retrieval_outputs/val_0.pt` from the **best** checkpoint; the last-epoch file is kept as
   `val_0_lastepoch.pt`. This does not change any metric.
6. It exports per-word scores for val and test, computed exactly as `TestRetrieval._get_retrieval_metrics`
   does for the libribrain50 vocabulary. These include a recomputed macro acc@10 and acc@1 as a consistency
   check, and in the smoke test they matched the logged values exactly.
7. It writes the following to `/kaggle/working/`:
   - `ref_summary.json`: `val_acc10`, `val_acc1`, `test_acc10`, `test_acc1` (all `..._vocab=libribrain50_macro_0`),
     `best_epoch`, `best_global_step`, `epochs_run`, `train_s`, `prepare_s`, `total_s`, all val (best checkpoint) and test
     metrics, segment counts, the overrides, and on failure the error and traceback.
   - `metrics_history.jsonl`: one row per validation pass (initial, per epoch, best re-validation) and per test pass,
     holding all logged metrics. It is flushed as it goes, so a killed run still leaves the learning curve.
   - `val_word_scores.csv` / `.npz` and `test_word_scores.csv` / `.npz`: one row per eval token whose word is in the
     50-word vocabulary. Columns are `word`, `sequence_id`, `timeline`, `rank`, `top10`, and `s_<w>`, the cosine score
     for each candidate word. `*_per_word.csv` holds n, acc10 and acc1 per word.
   - `run_folder/`: `config.yaml`, `retrieval_outputs/{val_0,val_0_lastepoch,test_0}.pt` (raw y_pred, y_true,
     text, sequence_id, timeline), `decoded_sentences/`, and `csv_logs/metrics.csv`.
   - `ref_log.txt`: the full log.
8. **Extras** (`run_extras`, infra/evaluation only, after everything above; failures are caught,
   listed in `extras_errors` and logged as `EXTRAS_FAILED`, and never lose the training results):
   - `best_state_dict.pt`: best-checkpoint weights, fp32, a plain tensor dict (`weights_only=True`
     loadable; the never-initialised unused `LazyLinear` `model.time_agg_out.Ua.*` is dropped). On by
     default now (`DASCOLI_SAVE_WEIGHTS=0` disables it); about 2.4 GB.
   - `RawMegInference`: standalone inference on raw 250 Hz epochs, mirroring the `Meg` feature exactly:
     per epoch pick MEG, `raw.filter(0.1, 40)`, `raw.resample(50)`; `RobustScaler` fitted on all
     samples of one file (the pipeline fits it per recording); 3 s window from `round(onset*50)`;
     subtract the mean of the window's first 0.5 s; clamp ±5; anything past the epoch end (or an explicit
     end time) is zero (as neuralset does at a recording end). Model: SimpleConv, L2-norm, transformer
     over the words of a sequence, L2-norm. In training/eval a **sequence** is the set of segments sharing
     `(sequence_id = pnpl sentenceidx, timeline)` *within one batch of 128* (sentences are cut at batch
     boundaries). Scores: cosine against the pipeline's own cached T5 embedding of each word, in VOCAB50
     column order. Column `it’s` is the text `its`, because the pipeline's text normalisation maps
     `it’s` to `its` and the repo vocabulary says `its`. Transcripts write the contraction `It's`
     (normalised to `it's`), so `scores_its_contraction` holds the cosine with `it's` as well.
   - **Known-answer check** on ses-11: the whole recording goes through the standalone path, using the
     pipeline's batch-split sequences. It is compared with the pipeline's preprocessed cache, the val
     loader's windows, `val_0.pt` y_pred, and `val_word_scores.npz`. The result is printed as
     `KNOWN-ANSWER CHECK pass|FAIL` and stored in `summary["inference_check"]`.
   - `val_ses11_{full,sentstart,isolated}_scores.npz` (all 3427 ses-11 tokens; `scores` [n,50],
     `words`, `onset_s` and `duration_s` in recording time, `avail_s`, `sequence_id`, `seq_index`,
     `in_vocab`):
     - **full** uses 3 s windows with sequence = whole sentence.
     - **sentstart** splits each sentence into `ceil(n/9)` near-equal consecutive chunks. MEG ends at
       the last word's onset+duration+1 s, and sequence = chunk.
     - **isolated** keeps 1 s of MEG after the onset, and sequence = the word alone.

     The acc10 over the 47 present candidates (macro) is logged for each variant and stored in
     `summary["val_trunc"]`.
   - `holdout_dascoli_scores.npz`: `scores` [960,50] in canonical row order (the masked words of each
     sentence, then the 92 isolated words), plus `avail_s`, `kind`, `sent_idx` and `word_idx`. One
     sentence is one sequence, and an isolated word is a sequence of length 1. The scaler is fitted
     per file. The holdout comes from `pnpl/LibriBrain-Competition-2026` on HF, or from
     `DASCOLI_HOLDOUT_DIR` (set by `smoke.sh`).
9. Its last line is always
   `REF_DONE val_acc10=... test_acc10=... val_acc1=... test_acc1=... best_epoch=... train_h=... inf_check=pass|FAIL inf_acc10=... val_acc10_full=... val_acc10_sentstart=... val_acc10_isolated=... holdout_rows=960 extras_errors=N status=ok|failed`.
   On failure the traceback is printed, a `REF_FAILED ...` line is logged, and outputs are still collected. The
   script exits with code 0 in both cases, so the `status=` field is what tells success from failure.

Checkpoints are **not** copied to `/kaggle/working`, because they are about 7.3 GB each. The best weights
alone are saved as `best_state_dict.pt` (about 2.4 GB; `DASCOLI_SAVE_WEIGHTS=0` disables it).

### Metric semantics (important when comparing with our pipeline)

The `libribrain50_macro` metric does not rank against all 50 vocabulary words:

- **Candidate set:** only the vocabulary words that actually occur in the evaluated split. That was
  47 words on ses-11 and 46 on ses-12.
- **Candidate embedding:** the T5 embedding of each word's first occurrence. The embeddings are
  non-contextual, so every occurrence is identical anyway.
- **Score:** each token's prediction is ranked by cosine against these candidates. Top-10 hit rates
  are averaged per word, then over words.

As a result, **chance is 10/47 = 0.213 on val and 10/46 = 0.217 on test, not 0.20**. The smoke test,
after one epoch on one session, gave exactly these values.

The evaluated tokens are all tokens of those words in the session: 1308 on val and 1367 on test.
These are not isolated words, and the model sees 3 s of MEG from each word's onset, so it has
sentence context.

## Server mode (rumo-server, all sub-0 data)

Env switches. All are off by default, and with all of them off `run.py` runs the Kaggle recipe:
- `DASCOLI_ALL_SUB0=1` uses query `subject == 'LibriBrain100/0'` (162 runs) and re-splits the data. Sherlock1
  ses-11 run 2 is val, ses-12 run 2 is test, and every other run is train, including pnpl's own MOCHATIMIT
  and TheMoth val/test runs. Segments are then slimmed for memory, keeping only the shared Meg event and a
  trimmed trigger dict; this is checked by recomputing probe items, which come out identical.
- `DASCOLI_N_SUBJECTS=1` reduces the subject slots from 500 to 1. The parameter count drops from 610.4 M to
  203.7 M (SimpleConv 2.2 M, transformer 201.4 M). Everything else is unchanged.
- `DASCOLI_TRUNC_AUG=1` zeroes, for a random half of the training words, the 3 s window after a cut drawn
  from the 868 holdout sentence rows' `avail_s` (median 1.94 s). This happens after baseline and clamp.
- `DASCOLI_MAX_TRAIN_HOURS` is set to 9 on the server.
- Smoke-only options: `DASCOLI_QUERY`, `DASCOLI_N_EPOCHS`, `DASCOLI_LIMIT_TRAIN_BATCHES` and `DASCOLI_NUM_WORKERS`.
- Logs record the parameter count, s/batch, the GPU memory peak and the PSS of the process tree.

Scripts: `smoke_work/server_smoke.sh` and `smoke_work/launch_real.sh`, copied to `~/dascoli/` on the server.

## Versions

Pinned in `run.py`, and exactly what the smoke test ran:
pnpl 0.2.0, exca 0.5.29, lightning 2.6.6, torchmetrics 1.9.0, x-transformers 2.31.6,
transformers 5.18.0, tokenizers 0.23.2, huggingface_hub 1.33.0, sentencepiece 0.2.2,
braindecode 1.8.1, mne 1.13.2, h5py 3.16.0, pydantic 2.13.5, pandas 3.0.6, numpy 2.5.3,
scipy 1.18.1, scikit-learn 1.9.1, pyarrow 25.0.1, nibabel 5.4.2, pyyaml 6.0.3.

- **torch** is whatever Kaggle has installed (about 2.11 + CUDA); it is constrained, never reinstalled.
  The smoke test used torch 2.11.0+cpu, torchvision 0.26.0+cpu and torchaudio 2.11.0+cpu.
- **Not installed:** wandb, kenlm, pytorch_lightning. They are not needed; see the patches below.
- **Python:** the smoke test ran on 3.14.7 (system). Kaggle runs 3.13.
- **Original instructions:** the README pinned only torch 2.3.1 and python 3.11. Everything else was unpinned
  (`pip install pnpl lightning wandb x_transformers kenlm transformers sentencepiece`), so these are newer
  versions of the same packages. `braindecode` and `torchvision` are imported by neuraltrain and were installed too.

## Deviations from the original setup

**There are no changes to the model, data, loss, metric or split.** The 12 runs, 1-10 / 11 / 12, are
selected by the grid's own `data.query`. Infra changes only:

Repo patches, in `patches/`:

1. `sentence_decoding/main.py`: `import wandb` and `from pytorch_lightning.loggers import WandbLogger`
   now happen only inside `if self.use_wandb:`. This avoids installing wandb and pytorch_lightning.
2. `sentence_decoding/decoder.py`: `import kenlm` is optional. The KenLM beam decoder is only built when
   `lm_path` exists, and in this grid `lm_path=None`, so the "Corr:" lines in `decoded_sentences` equal the greedy ones, as in the original run.

Overrides in `run.py`, all infra:

3. `use_wandb=False`.
4. `infra.cluster=None` and `infra.workdir=None`. The workdir setting is code-copying for slurm and points
   to a `projects` folder that does not exist. `Experiment.run`'s body is called directly instead of
   through exca's `TaskInfra.apply`, which would also try to pickle the returned Trainer as a cached result.
5. `data.num_workers = min(8, cpu_count)`, which is 4 on Kaggle. Sample order does not depend on this.
6. `multiprocessing.set_start_method("fork")`. This is the Linux default up to Python 3.13. Python 3.14's
   forkserver pickles the dataset, which contains the T5 model, and fails.
7. A `Trainer` subclass is injected as `sentence_decoding.main.pl.Trainer`, keeping all of the repo's own
   arguments and callbacks. It makes these changes:
   - **Logger:** with `use_wandb=False` the repo passes `logger=None`. The subclass substitutes a `CSVLogger`
     rooted at the run folder, so `retrieval_outputs/` and `decoded_sentences/` land there instead of in
     `lightning_logs/`.
   - **Callbacks:** adds a history callback (jsonl, progress lines, and a stop after
     `MAX_TRAIN_HOURS=4.0`, a guard against the 12 h Kaggle limit) and `TQDMProgressBar(refresh_rate=50)`
     to keep logs small.
   - **`inference_mode=False`:** the repo's `InitialEvaluation` calls `trainer.validate_loop.run()`, which
     runs under `torch.inference_mode`. The never-reset BLEU and WER states then become inference tensors,
     and the next in-fit validation crashes on their in-place update under current torchmetrics.
     `no_grad` gives identical numbers.
8. `trainer.test` and `trainer.validate` are called with `ckpt_path="best", weights_only=False`. The torch ≥ 2.6
   default `weights_only=True` refuses the checkpoint, which contains `UninitializedParameter`.
9. The extra best-checkpoint re-validation and the per-word export described above.

A version caveat that is not a code change: x-transformers 2.31.6 is the current release, the same as an
unpinned install by the organisers' instructions would give. Its internal defaults may differ from the
version used for the paper.

## Downloads (Kaggle)

- LibriBrain100 Sherlock1, 12 runs through pnpl from HF (`pnpl/LibriBrain`, `pnpl/LibriBrain2`): about **4.5 GB**,
  about 4.1 h of MEG. Train covers 10 runs (about 3.3 h, about 27k word segments, estimated from ses-10's 1868).
  Val ses-11 has 3427 segments and test ses-12 has 3576 (measured).
- `t5-large` from the HF hub: **2.95 GB** (`model.safetensors` 2,950,736,730 bytes, plus about 2 MB tokenizer and config).
  Only the encoder is loaded, about 1.3 GB in RAM.
- Disk in `/kaggle/temp` is about 25 GB at peak: data 4.5, T5 3, two checkpoints of 7.3 each, and caches.
  Free space is printed at start.

## Expected runtime on a T4 (estimate, not measured on GPU)

**Setup:** about 10-20 min. This covers pip, downloading 4.5 GB of MEG and 3 GB of T5, MEG
preprocessing, and T5-large embeddings of about 5-6k unique words on CPU. The smoke test computed
2111 words in 65 s on 4 threads.

**Per epoch:** about 1.5-3 min.
- **Train:** about 216 batches of 128. The GPU estimate is about 0.15-0.3 s per batch: about 150-250
  GFLOP forward and backward, plus an AdamW step over 610 M parameters, which is memory-bound.
  Data loading was measured at 0.09 s per batch with 4 workers locally and overlaps with compute.
- **Validation:** 27 batches plus retrieval and sentence metrics, about 10-20 s.
- **Checkpoints:** writing 7.3 GB each for `last.ckpt` (every epoch) and `best.ckpt` (on improvement),
  about 10-40 s each.

**Total:** at most 50 epochs, with early stopping (patience 10) likely earlier. That gives
**about 1-3 h total and under 4 h with high confidence**, well within Kaggle's 12 h. GPU memory for
weights, gradients and Adam state is about 9.8 GB, so roughly 11-12 GB of the T4's 15 GB.

## Local smoke test (`./smoke.sh`, log in `smoke_test.log`)

The smoke test runs the generated `run.py` itself on CPU, capped at 8 GB with `systemd-run` and
`OMP_NUM_THREADS=4`. It exercises the full code path: the pip-install step (a no-op locally), code
extraction, pnpl loading, MEG preprocessing, T5 embedding, initial validation, one training epoch,
checkpointing, testing on the best checkpoint, best re-validation, per-word export and output
collection.

Smoke-only overrides:
- train on ses-10 only, with val ses-11 and test ses-12;
- `n_epochs=1` and `num_workers=2`;
- `t5-small` as the text model (dim 512) and `n_subjects=10`.

The full 610 M-parameter model (with t5-large) needs more than 8 GB to train on CPU.
Separately, **t5-large was verified** through embedding computation and the initial validation pass;
see `smoke_work/smoke_try2_t5large_oom8G.log` and `smoke_try4_*`, which were killed by the memory cap
only when training started.

Extras smoke (2026-10-13, `SMOKE_TEXT_MODEL=t5-small SMOKE_N_SUBJECTS=10 ./smoke.sh`):
`KNOWN-ANSWER CHECK pass`. The input windows, y_pred and scores were bit-identical (max diff 0), with 0/1308
rank mismatches. The preprocessed recording differed from the pipeline cache by at most 3.8e-6 (float32 cache).
The holdout produced 960 rows. The 1-epoch model is collapsed, so all accuracies are at chance. A separate
local test with a random-init model confirmed that the standalone path equals the module's own
`cnn_forward`+`transformer_forward` exactly, while whole-sentence grouping differs on 423 tokens. The
training part sits near the 8 GB cap and was OOM-killed once out of three runs, before any extras code.

Result (original smoke): `status=ok`. `val_acc10 = 0.2128 = 10/47`, `test_acc10 = 0.2174 = 10/46` (chance, as expected
after one epoch on 15 batches). The per-word recomputation matches the logged metric exactly. The numbers
themselves are meaningless.

## Things that might break on Kaggle

- **pip pins vs. preinstalled packages.** Kaggle packages that depend on pandas<3 or transformers<5 only
  produce warnings. If a pinned wheel does not exist for Python 3.13, the script falls back to unpinned installs.
- **HF rate limits.** The downloads are unauthenticated: 12 MEG files and t5-large.
- **Disk.** About 25 GB is needed in `/kaggle/temp`, mostly the two 7.3 GB checkpoints.
- **Host RAM.** About 30 GB should be ample: T5-large 1.3 GB, MEG cache about 1 GB, four forked workers.
