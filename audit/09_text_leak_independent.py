"""Independent re-verification of split text-disjointness (item 2: "verify independently with your
OWN script; do not reuse audit_index.py logic"). Written from scratch against the raw event TSVs in
data/events, replicating none of audit_index.py's or text_overlap.py's code.

Three things checked that neither existing script directly isolates in one place:
  1. TIMIT/MOCHATIMIT: build_index.py splits by hashing the per-utterance sentence TEXT, computed
     independently per corpus (groupby is per-file). If the SAME spoken sentence text appears in both
     TIMIT and MOCHATIMIT (plausible: MOCHA-TIMIT reuses TIMIT prompts) and the two corpora normalise
     that text into slightly different strings, the md5 hash could put the TIMIT copy in train and the
     MOCHATIMIT copy in val/test (or vice versa) even though they are drawn from the very same hash
     function -- a genuine cross-corpus leak that a per-corpus-only check would miss.
  2. Sherlock val/test (ses-11/ses-12) and TheMoth val/test (ses-29/ses-30) text overlap checked
     against ALL training sessions across ALL tasks (not just same-task sessions), using exact-sentence
     and n-gram overlap, independently computed.
  3. A fuzzy/looser normalisation pass (collapsing whitespace, stripping any token that is purely
     non-alphabetic) to check the "0 overlap" conclusion is not an artefact of two transcription
     conventions spelling the same sentence slightly differently (which would make the strict check
     under-count real leakage).
"""
import glob
import hashlib
import os
import re
from collections import defaultdict

import pandas as pd

D = "/home/rumo/Work/python/competitions/libribrain2026/data/events/"


def norm_strict(w):
    return re.sub(r"[^a-z']", "", str(w).lower().replace("’", "'")).strip("'")


def norm_fuzzy(w):
    # looser: drop apostrophes too, so "it's" == "its", catching transcription-convention differences
    return re.sub(r"[^a-z]", "", str(w).lower().replace("’", "'"))


def load_sessions():
    sess = {}
    for p in sorted(glob.glob(D + "sub-0_*_events.tsv")):
        b = os.path.basename(p)
        ses = re.search(r"ses-(\d+)", b).group(1)
        task = re.search(r"task-([A-Za-z0-9]+)", b).group(1)
        ev = pd.read_csv(p, sep="\t", usecols=lambda c: c in ("kind", "segment", "sentenceidx", "wavile", "timemeg"))
        w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).sort_values("timemeg")
        by_wav = task in ("TIMIT", "MOCHATIMIT")
        key = w["wavile"].astype(str) if by_wav else w["sentenceidx"].astype(str)
        groups = [(k, list(g.segment)) for k, g in w.groupby(key, sort=False)]
        sess[(task, ses)] = dict(task=task, ses=ses, by_wav=by_wav, groups=groups)
    return sess


def text_split_like_build_index(text):
    """Exact re-implementation of lb/build_index.py's text_split hash rule (SA excluded separately)."""
    h = int(hashlib.md5(text.encode()).hexdigest(), 16) % 10
    return {0: "val", 1: "test"}.get(h, "train")


def part_of_session(task, ses):
    if task == "Sherlock1":
        return {"11": "val", "12": "test"}.get(ses, "train")
    if task == "TheMoth":
        return {"29": "val", "30": "test"}.get(ses, "train")
    return "train"  # TIMIT/MOCHATIMIT split per-utterance, not per-session (checked separately below)


def main():
    sess = load_sessions()
    print(f"loaded {len(sess)} sessions\n")

    # ---------------------------------------------------------------- part 1: TIMIT <-> MOCHATIMIT
    print("=== 1. cross-corpus TIMIT <-> MOCHATIMIT text-hash consistency ===")
    for normname, norm in [("strict", norm_strict), ("fuzzy", norm_fuzzy)]:
        by_corpus_text = defaultdict(dict)   # corpus -> text -> split
        texts_by_corpus = defaultdict(set)
        is_sa = defaultdict(set)
        for (task, ses), v in sess.items():
            if task not in ("TIMIT", "MOCHATIMIT"):
                continue
            for wav, words in v["groups"]:
                text = " ".join(n for n in map(norm, words) if n)
                if not text:
                    continue
                sa = bool(re.search(r"_SA\d", str(wav)))
                sp = "train" if sa else text_split_like_build_index(text)
                by_corpus_text[task][text] = sp
                texts_by_corpus[task].add(text)
                if sa:
                    is_sa[task].add(text)
        shared = texts_by_corpus["TIMIT"] & texts_by_corpus["MOCHATIMIT"]
        print(f"  [{normname}] TIMIT distinct texts {len(texts_by_corpus['TIMIT'])}, "
              f"MOCHATIMIT distinct texts {len(texts_by_corpus['MOCHATIMIT'])}, shared texts {len(shared)}")
        mismatches = [t for t in shared if by_corpus_text["TIMIT"][t] != by_corpus_text["MOCHATIMIT"][t]
                      and t not in is_sa["TIMIT"] and t not in is_sa["MOCHATIMIT"]]
        cross_leak = [(t, by_corpus_text["TIMIT"][t], by_corpus_text["MOCHATIMIT"][t]) for t in mismatches]
        print(f"  [{normname}] shared texts with DIFFERENT split in TIMIT vs MOCHATIMIT (cross-corpus leak "
              f"candidates): {len(cross_leak)}")
        for t, a, b in cross_leak[:5]:
            print(f"    MISMATCH: TIMIT={a} MOCHATIMIT={b}  text={t[:80]!r}")

    # ---------------------------------------------------------------- part 2: Sherlock/Moth val/test
    print("\n=== 2. Sherlock1/TheMoth val+test text vs ALL training sessions (every task) ===")

    def ngrams(words, n=6):
        return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

    train_words, train_sentences = [], set()
    for (task, ses), v in sess.items():
        if part_of_session(task, ses) != "train":
            continue
        for _, words in v["groups"]:
            w = [norm_strict(x) for x in words]
            train_words += [x for x in w if x]
            if len([x for x in w if x]) >= 4:
                train_sentences.add(" ".join(x for x in w if x))
    train_ng = ngrams(train_words)
    print(f"  train pool: {len(train_words)} words, {len(train_sentences)} distinct sentences (>=4 words), "
          f"{len(train_ng)} distinct 6-grams")

    for task, ses in [("Sherlock1", "11"), ("Sherlock1", "12"), ("TheMoth", "29"), ("TheMoth", "30")]:
        v = sess[(task, ses)]
        words, sentences = [], []
        for _, ws in v["groups"]:
            w = [norm_strict(x) for x in ws]
            words += [x for x in w if x]
            if len([x for x in w if x]) >= 4:
                sentences.append(" ".join(x for x in w if x))
        ng = ngrams(words)
        n_overlap_ng = len(ng & train_ng)
        n_verbatim = sum(s in train_sentences for s in sentences)
        print(f"  {task} ses-{ses} ({part_of_session(task, ses)}): {len(sentences)} sentences, "
              f"6-gram overlap with train {n_overlap_ng}/{len(ng)} ({n_overlap_ng/max(1,len(ng)):.2%}), "
              f"verbatim sentences in train {n_verbatim}/{len(sentences)}")

    print("\nDone. Compare against PLAN.md/text_overlap.log/audit_index.log claims (<1% Sherlock/Moth "
          "overlap, 0 TIMIT/MOCHA cross-split text leak) -- this script recomputes both independently.")


if __name__ == "__main__":
    main()
