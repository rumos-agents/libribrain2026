"""Build the word index and text-disjoint train/val/test split from sub-0 event TSVs.

Splits (see PLAN.md / text_overlap.log):
  - Sherlock1 ses-11 -> val, ses-12 -> test; TheMoth ses-29 -> val, ses-30 -> test (whole sessions).
  - TIMIT and MOCHATIMIT: per utterance by sentence TEXT: md5(text) % 10 == 0 -> val, == 1 -> test,
    else train; TIMIT SA utterances (2 texts read by every speaker) always train.
  - Everything else train.
Val/test utterances inside otherwise-train sessions become exclusion zones that training crops must
not overlap: [first onset - 0.5 s, last offset + 1.0 s].

Output (index.npz + index.json):
  words: sess (int16), onset (f8), dur (f4), unit (i4), label (i4, id in training vocab or -1),
         v50 (i1, id in VOCAB50 or -1), split (i1: 0 train, 1 val, 2 test), pos (i2, word idx in unit)
  json:  sessions [{sid, task, ses, run, part}], vocab [top-K train words], zones {sess: [[a, b], ...]}
"""
import argparse
import glob
import hashlib
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

from . import broad as broad_mod
from .common import VOCAB50_NORM, norm_word, session_id

SPLIT_ID = {"train": 0, "val": 1, "test": 2}
RARE = "<rare>"


def session_part(task, ses):
    if task == "Sherlock1":
        return {"11": "val", "12": "test"}.get(ses, "train")
    if task == "TheMoth":
        return {"29": "val", "30": "test"}.get(ses, "train")
    return "train"


def text_split(text, wav):
    if re.search(r"_SA\d", wav):
        return "train"
    h = int(hashlib.md5(text.encode()).hexdigest(), 16) % 10
    return {0: "val", 1: "test"}.get(h, "train")


def build(events_dir, out_dir, vocab_size=2000, min_count=3, broad_subjects=None):
    """broad_subjects: None (sub-0 only, as before) or broad subject numbers whose Sherlock1 sessions are
    appended after all sub-0 sessions as train-only data (see lb/broad.py)."""
    rows, sessions, zones = [], [], {}
    unit_counter = 0
    main_paths = sorted(glob.glob(os.path.join(events_dir, "sub-0_*_events.tsv")))
    for p in main_paths + broad_mod.event_paths(events_dir, broad_subjects):
        b = os.path.basename(p)
        subj = "0" if p in main_paths else broad_mod.subject_of_events(p)
        ses = re.search(r"ses-(\d+)", b).group(1)
        task = re.search(r"task-([A-Za-z0-9]+)", b).group(1)
        run = re.search(r"run-(\d+)", b).group(1)
        part = session_part(task, ses) if subj == "0" else "train"     # broad sessions: train only
        si = len(sessions)
        sessions.append(dict(sid=session_id(task, ses, run, subj), task=task, ses=ses, run=run, part=part,
                             **({} if subj == "0" else {"subject": subj})))
        ev = pd.read_csv(p, sep="\t", usecols=lambda c: c in ("kind", "segment", "sentenceidx", "wavile", "timemeg", "duration"))
        w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).sort_values("timemeg").copy()
        w["norm"] = w.segment.map(norm_word)
        w = w[w.norm != ""]
        w["duration"] = w.duration.fillna(0.3).clip(0.01, 2.0)
        by_wav = task in ("TIMIT", "MOCHATIMIT")
        key = w["wavile"].astype(str) if by_wav else w["sentenceidx"].astype(str)
        z = []
        for k, g in w.groupby(key, sort=False):
            if by_wav:
                sp = text_split(" ".join(g.norm), k)
                if sp != "train":
                    z.append([float(g.timemeg.iloc[0]) - 0.5, float((g.timemeg + g.duration).iloc[-1]) + 1.0])
            else:
                sp = part
            for pos, (t, d, n) in enumerate(zip(g.timemeg.values, g.duration.values, g.norm.values)):
                rows.append((si, float(t), float(d), unit_counter, n, SPLIT_ID[sp], pos))
            unit_counter += 1
        if z:
            zones[si] = z
    df = pd.DataFrame(rows, columns=["sess", "onset", "dur", "unit", "word", "split", "pos"])
    # vocab, train_counts and the summary use sub-0 words only (df); the saved arrays use all words (df_all)
    n_main = len(main_paths)
    is_main = df.sess.values < n_main
    df_all, df = df, df[is_main]
    cnt = Counter(df.word[df.split == 0])
    vocab = [w for w in VOCAB50_NORM]
    for w, c in cnt.most_common():
        if len(vocab) >= vocab_size or c < min_count:
            break
        if w not in vocab:
            vocab.append(w)
    vocab.append(RARE)                      # every word outside the top-K gets the <rare> class
    vid = {w: i for i, w in enumerate(vocab)}
    rare_id = vid[RARE]
    cnt[RARE] = int((~df.word[df.split == 0].isin(vid)).sum())
    v50 = {w: i for i, w in enumerate(VOCAB50_NORM)}
    df_main, df = df, df_all                           # save all words, sub-0 first
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "index.npz"),
             sess=df.sess.values.astype(np.int16), onset=df.onset.values, dur=df.dur.values.astype(np.float32),
             unit=df.unit.values.astype(np.int32), label=df.word.map(lambda x: vid.get(x, rare_id)).values.astype(np.int32),
             v50=df.word.map(lambda x: v50.get(x, -1)).values.astype(np.int8), split=df.split.values.astype(np.int8),
             pos=df.pos.values.astype(np.int16))
    np.save(os.path.join(out_dir, "words.npy"), np.array(df.word.astype(str).tolist(), dtype=str))   # word strings, row order
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(dict(sessions=sessions, vocab=vocab, zones={str(k): v for k, v in zones.items()},
                       train_counts={w: cnt.get(w, 0) for w in vocab}), f)
    if len(df) > len(df_main):
        d = df[~is_main]
        print(f"broad: {len(sessions) - n_main} sessions, words {len(d)}, units {d.unit.nunique()} (train only, "
              f"{(~d.word.isin(vid)).mean():.1%} map to {RARE}; not counted in vocab/train_counts)")
    df = df_main
    # summary
    print(f"sessions {len(sessions)}, words {len(df)}, units {unit_counter}, vocab {len(vocab)} incl. {RARE} "
          f"({cnt[RARE]} train tokens = {cnt[RARE] / (df.split == 0).sum():.1%} map to {RARE})")
    for s, name in [(0, "train"), (1, "val"), (2, "test")]:
        d = df[df.split == s]
        print(f"  {name:5s}: words {len(d):7d}  vocab50 tokens {d.word.isin(v50).sum():6d}  units {d.unit.nunique():6d}  "
              f"vocab50 classes present {d.word[d.word.isin(v50)].nunique()}")
    missing = [w for w in VOCAB50_NORM if cnt.get(w, 0) == 0]
    print(f"  vocab50 words absent from train: {missing}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a.events, a.out)
