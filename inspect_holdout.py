"""Inspect the deep-track (subj00) holdout .npz files: keys, shapes, scales, timing structure."""
import zipfile
import numpy as np

D = "/home/rumo/Work/python/competitions/libribrain2026/data/holdout/"
SENT = D + "subj00_holdout01_sentence.npz"
WORD = D + "subj00_holdout2_word.npz"


def describe(path):
    print(f"\n===== {path.split('/')[-1]} =====")
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            print(f"  member {info.filename:32s} compressed={info.compress_size/1e6:8.1f}MB raw={info.file_size/1e6:8.1f}MB")
    d = np.load(path, allow_pickle=True)
    out = {}
    for k in d.files:
        a = d[k]
        out[k] = a
        if a.ndim == 0 or a.size <= 4:
            print(f"  {k:28s} {a.dtype} shape={a.shape} value={a!r}")
        else:
            print(f"  {k:28s} {a.dtype} shape={a.shape}")
    return out


def meg_stats(name, meg, mask=None):
    print(f"\n--- MEG stats: {name} ---")
    x = meg if mask is None else meg  # mask handled per-sentence below
    flat = x.reshape(x.shape[0], x.shape[1], -1)
    print(f"  global: mean={x.mean():.4g} std={x.std():.4g} min={x.min():.4g} max={x.max():.4g}")
    ch_std = flat.std(axis=(0, 2))
    print(f"  per-channel std: min={ch_std.min():.4g} median={np.median(ch_std):.4g} max={ch_std.max():.4g}")
    # MEG systems: 102 magnetometers + 204 gradiometers; check if scales differ by channel group
    print(f"  per-channel std (first 12): {np.round(ch_std[:12], 4)}")
    zero_ch = np.where(ch_std == 0)[0]
    print(f"  all-zero channels: {zero_ch.tolist()}")
    print(f"  fraction of exact zeros: {(x == 0).mean():.4f}")
    print(f"  fraction |x|>5: {(np.abs(x) > 5).mean():.5f}, |x|>10: {(np.abs(x) > 10).mean():.6f}")


def main():
    s = describe(SENT)
    w = describe(WORD)

    sfreq = float(s["sfreq"])
    meg = s["meg"]
    n_times = s["sentence_n_times"]
    smask = s["sentence_sample_mask"]
    onsets = s["word_onsets_s"]
    wmask = s["word_mask"]

    print("\n--- sentence source structure ---")
    print(f"  n_sentences={meg.shape[0]}, padded T={meg.shape[2]} ({meg.shape[2]/sfreq:.2f}s)")
    print(f"  sentence durations (s): min={n_times.min()/sfreq:.2f} median={np.median(n_times)/sfreq:.2f} max={n_times.max()/sfreq:.2f} total={n_times.sum()/sfreq/60:.1f}min")
    print(f"  sample_mask consistent with n_times: {np.array_equal(smask.sum(1), n_times)}")
    nw = wmask.sum(1)
    print(f"  words/sentence: min={nw.min()} median={np.median(nw)} max={nw.max()} total={nw.sum()}")
    print(f"  words/sentence histogram: {np.bincount(nw).tolist()}")
    # Is the word mask a prefix (contiguous) or are there gaps (i.e. only vocab words kept)?
    contiguous = all(np.all(wmask[i, : nw[i]]) for i in range(len(nw)))
    print(f"  word_mask is a contiguous prefix in every sentence: {contiguous}")
    nan_in_valid = np.isnan(onsets[wmask]).sum()
    print(f"  NaN onsets among valid words: {nan_in_valid}; non-NaN among invalid: {(~np.isnan(onsets[~wmask])).sum()}")

    # Timing of words within sentence
    first = np.array([onsets[i, wmask[i]].min() for i in range(len(nw)) if nw[i] > 0])
    print(f"  first-word onset (s): min={first.min():.3f} median={np.median(first):.3f} max={first.max():.3f}")
    gaps = []
    for i in range(len(nw)):
        o = onsets[i, wmask[i]]
        if len(o) > 1:
            gaps.append(np.diff(o))
    gaps = np.concatenate(gaps)
    print(f"  inter-onset gaps (s): min={gaps.min():.3f} p5={np.percentile(gaps,5):.3f} median={np.median(gaps):.3f} p95={np.percentile(gaps,95):.3f} max={gaps.max():.3f}")
    print(f"  negative/zero gaps (unsorted onsets?): {(gaps <= 0).sum()}")
    last_to_end = np.array([n_times[i] / sfreq - onsets[i, wmask[i]].max() for i in range(len(nw)) if nw[i] > 0])
    print(f"  last onset -> sentence end (s): min={last_to_end.min():.3f} median={np.median(last_to_end):.3f} max={last_to_end.max():.3f}  (sentence_extra_end_s={float(s['sentence_extra_end_s'])})")
    # Onset quantisation: are onsets on the sample grid?
    resid = np.abs(onsets[wmask] * sfreq - np.round(onsets[wmask] * sfreq))
    print(f"  onsets on 250Hz grid: max residual {resid.max():.4g} samples")
    # Repeated sentences? Compare onset patterns (relative to first word).
    pats = {}
    for i in range(len(nw)):
        o = onsets[i, wmask[i]]
        key = tuple(np.round(o - o.min(), 2))
        pats.setdefault(key, []).append(i)
    reps = [v for v in pats.values() if len(v) > 1]
    print(f"  distinct onset patterns: {len(pats)} of {len(nw)} sentences; patterns occurring >1x: {len(reps)} (sizes {sorted(len(v) for v in reps)[-10:]})")

    # Padding check: values beyond n_times are exactly 0?
    pad_vals = np.concatenate([meg[i, :, n_times[i]:].ravel() for i in range(min(50, len(nw)))])
    print(f"  padding values beyond n_times all zero: {np.all(pad_vals == 0)}")

    valid_meg = np.concatenate([meg[i, :, : n_times[i]] for i in range(len(nw))], axis=1)[None]
    meg_stats("sentence (valid samples only)", valid_meg)

    print("\n--- word source structure ---")
    wm = w["meg"]
    print(f"  n_epochs={wm.shape[0]}, samples={wm.shape[2]} ({wm.shape[2]/float(w['sfreq']):.3f}s), tmin={w.get('tmin')}, tmax={w.get('tmax')}")
    meg_stats("word epochs", wm)

    # Do isolated words repeat? Look at correlation of evoked-ish (low-passed, channel-avg-removed) patterns.
    X = wm.reshape(wm.shape[0], -1).astype(np.float64)
    X = X - X.mean(1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    C = X @ X.T
    np.fill_diagonal(C, np.nan)
    nn = np.nanmax(C, axis=1)
    print(f"  word-epoch nearest-neighbour correlation: median={np.median(nn):.3f} p95={np.percentile(nn,95):.3f} max={np.nanmax(nn):.3f}")
    print(f"  off-diagonal corr: mean={np.nanmean(C):.4f} std={np.nanstd(C):.4f}")

    # Sentence word windows (canonical 1s from onset) for comparison
    win = int(round(sfreq))
    sw = []
    for i in range(len(nw)):
        for o in onsets[i, wmask[i]]:
            st = int(round(o * sfreq))
            sw.append(meg[i, :, st : st + win])
    sw = np.stack(sw)
    print(f"\n  sentence-word windows: {sw.shape}; std={sw.std():.4g} vs word-epoch std={wm.std():.4g}")
    # overlap of consecutive windows
    print(f"  fraction of sentence windows overlapping the next word's window (gap<1s): {(gaps < 1.0).mean():.3f}")

    # Any other metadata arrays printed fully if small
    for k, a in {**s, **w}.items():
        if a.dtype == object or (a.ndim >= 1 and a.size <= 20 and k not in ("meg",)):
            print(f"  [{k}] = {a}")


if __name__ == "__main__":
    main()
