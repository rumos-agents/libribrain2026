"""Stimulus-text overlap between official train / val / test sessions (sub-0).

The competition holdout uses entirely new stimuli, so our val/test must not share text with train,
otherwise a model can score by recognising memorised context rather than decoding brain signal.

Reports:
  - per val/test session: % of its word 6-grams that also occur in train; % of sentences (>=4 words)
    that occur verbatim in train
  - val vs test overlap per corpus
  - session pairs (any partition) sharing >20% of 6-grams (repeated stimuli)
  - TIMIT: utterance ids, distinct texts, repeats
"""
import glob
import os
import re
from collections import defaultdict
import pandas as pd

D = "/home/rumo/Work/python/competitions/libribrain2026/data/events/"


def norm(w):
    return re.sub(r"[^a-z']", "", str(w).lower().replace("’", "'"))


def partition(task, ses):
    if task == "Sherlock1" and ses == "11":
        return "val"
    if task == "Sherlock1" and ses == "12":
        return "test"
    if task == "MOCHATIMIT":
        return {"2": "val", "3": "test"}.get(ses, "train")
    if task == "TheMoth":
        return {"29": "val", "30": "test"}.get(ses, "train")
    return "train"


def load():
    sess = {}
    for p in sorted(glob.glob(D + "sub-0_*_events.tsv")):
        b = os.path.basename(p)
        ses = re.search(r"ses-(\d+)", b).group(1)
        task = re.search(r"task-([A-Za-z0-9]+)", b).group(1)
        ev = pd.read_csv(p, sep="\t", usecols=lambda c: c in ("kind", "segment", "sentenceidx", "wavile", "timemeg"))
        w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).sort_values("timemeg")
        key = w["wavile"].astype(str) if task in ("TIMIT", "MOCHATIMIT") else w["sentenceidx"].astype(str)
        sents = [(k, [norm(x) for x in g.segment]) for k, g in w.groupby(key, sort=False)]
        sess[(task, ses)] = dict(part=partition(task, ses), sents=sents, words=[norm(x) for x in w.segment])
    return sess


def ngrams(words, n=6):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def main():
    sess = load()
    print(f"{len(sess)} sessions")
    train_ng, train_sent = set(), set()
    for (t, s), v in sess.items():
        if v["part"] == "train":
            train_ng |= ngrams(v["words"])
            train_sent |= {" ".join(x) for _, x in v["sents"] if len(x) >= 4}

    print("\n== val/test sessions vs train ==")
    for (t, s), v in sess.items():
        if v["part"] == "train":
            continue
        ng = ngrams(v["words"])
        sents = [" ".join(x) for _, x in v["sents"] if len(x) >= 4]
        print(f"  {t:11s} ses-{s:3s} {v['part']:5s}: 6-grams in train {len(ng & train_ng)/max(1,len(ng)):6.1%}  "
              f"sentences verbatim in train {sum(x in train_sent for x in sents)}/{len(sents)}")

    print("\n== val vs test per corpus ==")
    by = defaultdict(dict)
    for (t, s), v in sess.items():
        if v["part"] != "train":
            by[t][v["part"]] = v
    for t, d in by.items():
        if "val" in d and "test" in d:
            a, b = ngrams(d["val"]["words"]), ngrams(d["test"]["words"])
            sa = {" ".join(x) for _, x in d["val"]["sents"] if len(x) >= 4}
            sb = {" ".join(x) for _, x in d["test"]["sents"] if len(x) >= 4}
            print(f"  {t:11s}: test 6-grams also in val {len(a & b)/max(1,len(b)):6.1%}; shared sentences {len(sa & sb)} (val {len(sa)}, test {len(sb)})")

    print("\n== session pairs sharing >20% of 6-grams (repeated stimuli) ==")
    keys = list(sess)
    ngs = {k: ngrams(sess[k]["words"]) for k in keys}
    n_pairs = 0
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] in ("TIMIT",) and b[0] in ("TIMIT",):
                continue  # handled below
            inter = len(ngs[a] & ngs[b])
            frac = inter / max(1, min(len(ngs[a]), len(ngs[b])))
            if frac > 0.2:
                n_pairs += 1
                print(f"  {a[0]} ses-{a[1]} ({sess[a]['part']}) ~ {b[0]} ses-{b[1]} ({sess[b]['part']}): {frac:.0%}")
    print(f"  ({n_pairs} pairs)")

    print("\n== TIMIT utterances ==")
    utt = []
    for (t, s), v in sess.items():
        if t == "TIMIT":
            for k, x in v["sents"]:
                utt.append((s, os.path.basename(k), " ".join(x)))
    df = pd.DataFrame(utt, columns=["ses", "wav", "text"])
    df["kind"] = df.wav.str.extract(r"_(S[AIX])\d+")[0]
    print(f"  utterances {len(df)}, distinct texts {df.text.nunique()}, kinds {df.kind.value_counts().to_dict()}")
    rep = df.groupby("text").size()
    print(f"  texts read more than once: {(rep > 1).sum()} (max repeats {rep.max()}); utterances with a repeated text: {rep[rep > 1].sum()}")
    sess_per_text = df.groupby("text").ses.nunique()
    print(f"  repeated texts spanning >1 session: {(sess_per_text > 1).sum()}")


if __name__ == "__main__":
    main()
