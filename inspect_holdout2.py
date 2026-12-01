"""Deeper holdout inspection: compare subj00 holdout against one training session (Sherlock1 ses-10).

Questions:
  1. Same units / channel order / per-channel scale as the training h5?
  2. Same spectrum (filter band, line noise)?
  3. Timing: do holdout inter-onset gaps look like consecutive words of natural speech
     (=> sentences consist only of vocab words) or like gaps between vocab words in
     natural speech (=> non-vocab words are present but unmarked)?
  4. Are onsets correctly aligned? (auditory evoked response ~100 ms after onset)
  5. Do the isolated word epochs contain repeats (clusters)?
"""
import numpy as np
import pandas as pd
import h5py
from scipy.signal import welch

ROOT = "/home/rumo/Work/python/competitions/libribrain2026/data/"
SENT = ROOT + "holdout/subj00_holdout01_sentence.npz"
WORD = ROOT + "holdout/subj00_holdout2_word.npz"
H5 = ROOT + "train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
EV = ROOT + "train/sub-0_ses-10_task-Sherlock1_run-1_events.tsv"
SF = 250.0


def norm_word(w):
    return str(w).strip().lower().replace("’", "'").strip(".,;:!?\"()")


def main():
    vocab = open(ROOT + "vocabulary.csv").read().strip().split(",")
    vocab_n = {norm_word(v) for v in vocab}
    s = np.load(SENT)
    w = np.load(WORD)
    meg_s, n_t, onsets, wmask = s["meg"], s["sentence_n_times"], s["word_onsets_s"], s["word_mask"]
    meg_w = w["meg"]

    with h5py.File(H5) as f:
        tr = f["data"][:]
        types = np.array([t.strip() for t in f.attrs["channel_types"].split(",")])
    ev = pd.read_csv(EV, sep="\t")
    words = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).copy()
    words["w"] = words.segment.map(norm_word)

    # ---- 1. scale / channel order
    print("== 1. scale & channel order ==")
    hs = np.concatenate([meg_s[i, :, : n_t[i]] for i in range(len(n_t))], axis=1)
    std_h = hs.std(1)
    std_t = tr.std(1)
    std_w = meg_w.transpose(1, 0, 2).reshape(306, -1).std(1)
    for typ in ("mag", "grad"):
        m = types == typ
        print(f"  {typ:4s} (n={m.sum()}): median std train={np.median(std_t[m]):.3g}  holdout-sent={np.median(std_h[m]):.3g}  holdout-word={np.median(std_w[m]):.3g}")
    print(f"  corr(log per-channel std, train vs holdout-sent) = {np.corrcoef(np.log(std_t), np.log(std_h))[0,1]:.3f}")
    print(f"  corr(log per-channel std, train vs holdout-word) = {np.corrcoef(np.log(std_t), np.log(std_w))[0,1]:.3f}")
    ratio = std_h / std_t
    print(f"  per-channel std ratio holdout/train: median={np.median(ratio):.3f} p5={np.percentile(ratio,5):.3f} p95={np.percentile(ratio,95):.3f}")
    # Per-channel std is roughly session-specific; also compare to a channel-shuffled baseline
    rng = np.random.default_rng(0)
    shuf = [np.corrcoef(np.log(std_t), np.log(rng.permutation(std_h)))[0, 1] for _ in range(200)]
    print(f"  (null with shuffled channels: corr mean={np.mean(shuf):.3f}, max={np.max(shuf):.3f})")

    # ---- 2. spectrum
    print("\n== 2. spectrum (median over channels, mags and grads separately, relative dB) ==")
    f_t, p_t = welch(tr[:, : 250 * 600], fs=SF, nperseg=500)
    p_h = np.mean([welch(meg_s[i, :, : n_t[i]], fs=SF, nperseg=min(250, n_t[i]))[1] for i in range(len(n_t)) if n_t[i] >= 250], axis=0)
    f_h = welch(meg_s[0, :, : n_t[0]], fs=SF, nperseg=min(250, n_t[0]))[0]
    p_w = welch(meg_w, fs=SF, nperseg=250, axis=-1)[1].mean(0)
    for typ in ("mag", "grad"):
        m = types == typ
        print(f"  [{typ}]  freq:  train  holdout-sent  holdout-word   (dB re. 10 Hz)")
        for fq in (0.5, 1, 2, 5, 10, 20, 40, 50, 60, 80, 100, 110, 120, 124):
            def db(f, p):
                i = np.argmin(np.abs(f - fq))
                i10 = np.argmin(np.abs(f - 10))
                return 10 * np.log10(np.median(p[m, i]) / np.median(p[m, i10]))
            print(f"     {fq:6.1f} {db(f_t,p_t):7.1f} {db(f_h,p_h):12.1f} {db(f_h,p_w):12.1f}")

    # ---- 3. timing
    print("\n== 3. timing ==")
    words = words.sort_values("timemeg")
    t = words.timemeg.values
    gaps_all = np.diff(t)
    gaps_all = gaps_all[(gaps_all > 0) & (gaps_all < 2)]
    print(f"  train: consecutive-word gaps (any words): p5={np.percentile(gaps_all,5):.3f} median={np.median(gaps_all):.3f} p95={np.percentile(gaps_all,95):.3f}")
    in_v = words.w.isin(vocab_n).values
    print(f"  train: fraction of word tokens in vocab = {in_v.mean():.3f} ({in_v.sum()} of {len(in_v)})")
    tv = t[in_v]
    gv = np.diff(tv)
    gv = gv[(gv > 0) & (gv < 2)]
    print(f"  train: gaps between successive VOCAB words: p5={np.percentile(gv,5):.3f} median={np.median(gv):.3f} p95={np.percentile(gv,95):.3f}")
    print(f"  train word durations: median={words.duration.median():.3f}")
    hg = np.concatenate([np.diff(onsets[i, wmask[i]]) for i in range(len(n_t)) if wmask[i].sum() > 1])
    print(f"  holdout-sent gaps: p5={np.percentile(hg,5):.3f} median={np.median(hg):.3f} p95={np.percentile(hg,95):.3f}")
    # smallest gaps -> what kind of word pairs in training are that close?
    print(f"  holdout gaps <0.05s: {(hg < 0.05).sum()}  | train any-word gaps <0.05s frac: {(gaps_all<0.05).mean():.3f}, holdout frac: {(hg<0.05).mean():.3f}")
    # Speech rate inside holdout sentences: words / (last onset - first onset)
    nw = wmask.sum(1)
    span = np.array([onsets[i, wmask[i]].max() - onsets[i, wmask[i]].min() for i in range(len(n_t))])
    ok = nw > 1
    print(f"  holdout words per second within sentence: median={np.median((nw[ok]-1)/span[ok]):.2f}")
    print(f"  first-word onset >0.05s in {(onsets[:,0] > 0.05).sum()} of {len(n_t)} sentences; values: {np.round(np.sort(onsets[onsets[:,0]>0.05,0]),2).tolist()}")
    # sentence-start-to-first-onset for training sentences, for reference
    # train sentence lengths (in words) of natural sentences
    sl = words.groupby("sentenceidx").size()
    print(f"  train sentence length (words): median={sl.median()} p5={sl.quantile(.05)} p95={sl.quantile(.95)}")
    # how many training sentences consist ONLY of vocab words?
    only_v = words.groupby("sentenceidx").w.apply(lambda x: x.isin(vocab_n).all())
    print(f"  train sentences made only of vocab words: {only_v.sum()} of {len(only_v)}")

    # ---- 4. evoked alignment: global field power of the average response
    print("\n== 4. evoked responses (RMS over grads of across-trial mean, per 40 ms bin) ==")
    g = types == "grad"

    def evoked_profile(X):  # X: (n, 306, 250)
        X = X - X[:, :, :5].mean(-1, keepdims=True)
        ev_ = X.mean(0)[g]
        rms = np.sqrt((ev_ ** 2).mean(0))
        return rms.reshape(-1, 10).mean(1)  # 25 bins of 40 ms

    idx = (words.timemeg.values * SF).round().astype(int)
    sel = idx[in_v]
    sel = sel[(sel > 0) & (sel + 250 < tr.shape[1])]
    rng.shuffle(sel)
    Xtr = np.stack([tr[:, i : i + 250] for i in sel[:2000]])
    Xh = []
    for i in range(len(n_t)):
        for o in onsets[i, wmask[i]]:
            st = int(round(o * SF))
            Xh.append(meg_s[i, :, st : st + 250])
    Xh = np.stack(Xh)
    rnd = rng.integers(0, tr.shape[1] - 250, 2000)
    Xrnd = np.stack([tr[:, i : i + 250] for i in rnd])
    prof = {"train vocab words": evoked_profile(Xtr), "train random times": evoked_profile(Xrnd),
            "holdout sentence words": evoked_profile(Xh), "holdout isolated words": evoked_profile(meg_w)}
    print("  bin(ms) " + " ".join(f"{k[:22]:>23s}" for k in prof))
    for b in range(25):
        print(f"  {b*40:4d}    " + " ".join(f"{prof[k][b]:23.3g}" for k in prof))
    print(f"  n: train={len(Xtr)} holdout-sent={len(Xh)} holdout-word={len(meg_w)}")
    print("  (RMS of a mean over n trials has a noise floor ~ std/sqrt(n); compare shapes, not levels)")

    # ---- 5. isolated words: repeats?
    print("\n== 5. isolated-word similarity (low-passed to ~12.5 Hz by 20 ms bin-averaging) ==")

    def feats(X, roll=None):
        X = X - X[:, :, :5].mean(-1, keepdims=True)
        if roll is not None:
            X = np.stack([np.roll(x, r, axis=-1) for x, r in zip(X, roll)])
        X = X.reshape(X.shape[0], 306, 50, 5).mean(-1)
        X = X / std_w[None, :, None]
        X = X.reshape(X.shape[0], -1)
        X = X - X.mean(1, keepdims=True)
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    def nn_stats(F):
        C = F @ F.T
        np.fill_diagonal(C, -np.inf)
        return C.max(1), C

    nn, C = nn_stats(feats(meg_w))
    nn0, _ = nn_stats(feats(meg_w, roll=rng.integers(25, 225, len(meg_w))))
    print(f"  NN corr real: median={np.median(nn):.3f} p90={np.percentile(nn,90):.3f} max={nn.max():.3f}")
    print(f"  NN corr null (random circular time shift): median={np.median(nn0):.3f} p90={np.percentile(nn0,90):.3f} max={nn0.max():.3f}")
    mutual = [(i, int(np.argmax(C[i]))) for i in range(len(C)) if int(np.argmax(C[int(np.argmax(C[i]))])) == i and i < int(np.argmax(C[i]))]
    print(f"  mutual-NN pairs: {len(mutual)}; their corrs: {sorted(np.round([C[i,j] for i,j in mutual],3).tolist())[-10:]}")
    # Same thing for sentence windows vs isolated: are isolated words similar to sentence words?
    Fh = feats(Xh)
    Fw = feats(meg_w)
    cross = (Fw @ Fh.T).max(1)
    print(f"  isolated->nearest sentence-word corr: median={np.median(cross):.3f} max={cross.max():.3f}")

    # duplicate onset pattern sentences
    print("\n== 6. sentences with identical onset patterns ==")
    pats = {}
    for i in range(len(n_t)):
        o = onsets[i, wmask[i]]
        pats.setdefault(tuple(np.round(o - o.min(), 2)), []).append(i)
    for k, v in pats.items():
        if len(v) > 1:
            print(f"  sentences {v}: rel onsets {k}, n_times {[int(n_t[i]) for i in v]}")
            a, b = v[:2]
            L = min(n_t[a], n_t[b])
            xa = meg_s[a, g, :L].ravel()
            xb = meg_s[b, g, :L].ravel()
            print(f"  raw MEG corr between them (grads): {np.corrcoef(xa, xb)[0,1]:.3f}")


if __name__ == "__main__":
    main()
