"""Two-fold cross-fitting of holdout-like sentences.

Holdout-like = a TRAIN unit (sentence) of MIN_W..MAX_W words whose words are all among the VOCAB_N most frequent
vocabulary entries (index vocab ids < VOCAB_N; the 50 competition words come first), main subject only.
Fold = md5(sentence text) % 2, so identical texts always share a fold (no leak through repeated phrases).

build(index_dir, out_npz): writes unit ids (global, index.npz 'unit') and their fold.
apply(index, fold_file, fold, log): in a loaded lb.data.Index, turns that fold's units into VALIDATION units and adds
exclusion zones [first onset - 0.5 s, last offset + 1.0 s] so that no training crop (incl. long multi-sentence
crops) overlaps them. The other fold stays in training.
"""
import hashlib
import json
import os

import numpy as np

VOCAB_N, MIN_W, MAX_W = 200, 3, 10
MAX_REPEAT = 20          # drop texts read many times (TIMIT calibration sentences, e.g. one text 630x)
PRE, POST = 0.5, 1.0


def build(index_dir, out_npz, vocab_n=VOCAB_N):
    z = np.load(os.path.join(index_dir, "index.npz"))
    meta = json.load(open(os.path.join(index_dir, "index.json")))
    vocab = meta["vocab"]
    main = np.array([s.get("subject", "0") == "0" for s in meta["sessions"]])
    unit, lab, split, sess = z["unit"], z["label"], z["split"], z["sess"]
    starts = np.r_[0, np.nonzero(unit[1:] != unit[:-1])[0] + 1]
    ends = np.r_[starts[1:], len(unit)]
    uid, fold, nwords, texts = [], [], [], []
    for s, e in zip(starts, ends):
        if split[s] != 0 or not main[sess[s]] or not (MIN_W <= e - s <= MAX_W) or not (lab[s:e] < vocab_n).all():
            continue
        text = " ".join(vocab[i] for i in lab[s:e])
        uid.append(int(unit[s]))
        fold.append(int(hashlib.md5(text.encode()).hexdigest(), 16) % 2)
        nwords.append(e - s)
        texts.append(text)
    from collections import Counter
    cnt = Counter(texts)
    keep = np.array([cnt[t] <= MAX_REPEAT for t in texts])
    uid, fold, nwords, texts = (np.array(x)[keep] for x in (uid, fold, nwords, texts))
    np.savez(out_npz, unit=uid, fold=fold, nwords=nwords, text=texts)
    return uid, fold


def apply(index, fold_file, fold, log=print):
    f = np.load(fold_file)
    units = set(f["unit"][f["fold"] == fold].tolist())
    w = index.w
    m = np.isin(w["unit"], list(units))
    w["split"][m] = 1
    starts = index.unit_start
    index.unit_split = w["split"][starts]
    n_zone = 0
    for u in np.nonzero(np.isin(w["unit"][starts], list(units)))[0]:
        st, ln, sess = index.unit_start[u], index.unit_len[u], int(index.unit_sess[u])
        a = float(w["onset"][st]) - PRE
        b = float(w["onset"][st + ln - 1] + w["dur"][st + ln - 1]) + POST
        z = index.zones.get(sess)
        index.zones[sess] = np.array([[a, b]]) if z is None or len(z) == 0 else np.vstack([z, [[a, b]]])
        n_zone += 1
    log(f"fold {fold}: {int(m.sum())} words in {n_zone} holdout-like units moved to validation (+zones); "
        f"other fold ({int((f['fold'] != fold).sum())} units) stays in training")
    return units


if __name__ == "__main__":
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    uid, fold = build(os.path.join(root, "data/index"), os.path.join(root, "data/index/folds_top200.npz"))
    print(f"{len(uid)} holdout-like train units; fold sizes {np.bincount(fold)}")
