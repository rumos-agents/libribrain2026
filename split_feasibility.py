"""Can training data be cut into holdout-like examples?

Per corpus (from a few event files each): sentence lengths/durations, silence before sentences,
vocab coverage, and how many holdout-like units exist:
  - sentence-like: a sentence (or a run of consecutive vocab words) of 2-9 words, all in vocab
  - isolated-like: a vocab word with >=0.5 s of silence before AND after it
Holdout reference: 156 sentences of 1-9 words (median 5), all words scored; 92 isolated words.
Tiny memory footprint (event TSVs only).
"""
import glob
import os
import numpy as np
import pandas as pd

D = "/home/rumo/Work/python/competitions/libribrain2026/data/"


def norm(w):
    return str(w).strip().lower().replace("’", "'").strip(".,;:!?\"()-")


def main():
    vocab = {norm(v) for v in open(D + "vocabulary.csv").read().strip().split(",")}
    rows = []
    for path in sorted(glob.glob(D + "events/*.tsv")):
        corpus = os.path.basename(path).split("task-")[1].split("_")[0]
        ev = pd.read_csv(path, sep="\t")
        w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).sort_values("timemeg").copy()
        w["v"] = w.segment.map(norm).isin(vocab)
        t, dur = w.timemeg.values, w.duration.fillna(0).values
        hours = (t.max() - t.min()) / 3600
        # silence before each word = onset - previous word offset
        gap_before = np.r_[np.inf, t[1:] - (t[:-1] + dur[:-1])]
        gap_after = np.r_[t[1:] - (t[:-1] + dur[:-1]), np.inf]
        # sentence stats: use wavfile for TIMIT/MOCHA (one stimulus per sentence), sentenceidx otherwise
        key = "wavile" if corpus in ("TIMIT", "MOCHATIMIT") else "sentenceidx"
        g = w.groupby(w[key].astype(str))
        n_words = g.size()
        all_v = g.v.all()
        sent_start_gap = pd.Series(gap_before, index=w.index).groupby(w[key].astype(str)).first()
        # longest runs of consecutive vocab words within a sentence (candidate sub-sentence chunks)
        runs = []
        for _, s in g:
            r = 0
            for isv in s.v.values:
                if isv:
                    r += 1
                else:
                    if r: runs.append(r)
                    r = 0
            if r: runs.append(r)
        runs = np.array(runs)
        iso = (w.v.values & (gap_before >= 0.5) & (gap_after >= 0.5)).sum()
        rows.append(dict(
            file=os.path.basename(path)[:34], corpus=corpus, hours=round(hours, 2), words=len(w),
            vocab_frac=round(w.v.mean(), 3), vocab_words=int(w.v.sum()),
            sentences=len(n_words), sent_len_med=float(n_words.median()),
            sent_silence_before_med=round(float(sent_start_gap.replace(np.inf, np.nan).median()), 2),
            all_vocab_sents=int(all_v.sum()),
            vocab_runs_ge2=int((runs >= 2).sum()), vocab_runs_ge4=int((runs >= 4).sum()),
            isolated_like=int(iso),
        ))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
