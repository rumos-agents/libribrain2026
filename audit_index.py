"""Audit data/index: counts per corpus x split, totals, and text leakage of val/test units into train."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd

D = "/home/rumo/Work/python/competitions/libribrain2026/data/index/"


def main():
    z = np.load(D + "index.npz")
    meta = json.load(open(D + "index.json"))
    S = meta["sessions"]
    df = pd.DataFrame({k: z[k] for k in z.files})
    df["task"] = [S[i]["task"] for i in df.sess]
    df["corpus"] = df.task.where(~df.task.str.startswith("Sherlock"), "Sherlock")
    df["is50"] = df.v50 >= 0
    print("words per corpus x split (split: 0 train, 1 val, 2 test)")
    print(df.pivot_table(index="corpus", columns="split", values="onset", aggfunc="count", fill_value=0, margins=True))
    print("\ncompetition-vocab tokens per corpus x split")
    print(df[df.is50].pivot_table(index="corpus", columns="split", values="onset", aggfunc="count", fill_value=0, margins=True))
    print("\nunits per corpus x split")
    u = df.groupby("unit").agg(corpus=("corpus", "first"), split=("split", "first"), nsplit=("split", "nunique"), n=("onset", "size"))
    print(pd.crosstab(u.corpus, u.split, margins=True))
    print(f"units with mixed split labels: {(u.nsplit > 1).sum()}")
    print(f"sessions per corpus: {pd.Series([s['task'] if not s['task'].startswith('Sherlock') else 'Sherlock' for s in S]).value_counts().to_dict()}")
    nz = sum(len(v) for v in meta["zones"].values())
    print(f"exclusion zones: {nz}; val+test units in TIMIT/MOCHA: {((u.split > 0) & u.corpus.isin(['TIMIT', 'MOCHATIMIT'])).sum()}")

    # leakage: rebuild unit texts from vocab ids is lossy (OOV = -1), so use label sequences incl. -1 only as a
    # coarse check; exact check below uses the event files.
    import glob, os, re
    from lb.common import norm_word
    texts = defaultdict(set)
    ev_dir = "/home/rumo/Work/python/competitions/libribrain2026/data/events/"
    unit_text = {}
    for si, s in enumerate(S):
        p = os.path.join(ev_dir, f"sub-0_ses-{s['ses']}_task-{s['task']}_run-{s['run']}_events.tsv")
        if s["task"] not in ("TIMIT", "MOCHATIMIT"):
            continue
        ev = pd.read_csv(p, sep="\t")
        w = ev[ev.kind == "word"].dropna(subset=["segment", "timemeg"]).sort_values("timemeg")
        for wav, g in w.groupby(w.wavile.astype(str), sort=False):
            unit_text[(si, wav)] = " ".join(n for n in map(norm_word, g.segment) if n)
    d = df[df.corpus.isin(["TIMIT", "MOCHATIMIT"])]
    first = d.groupby("unit").agg(sess=("sess", "first"), onset=("onset", "first"), split=("split", "first"))
    # map unit -> text via the order of wav groups within each session (same order as build_index)
    by_sess = defaultdict(list)
    for (si, wav), t in unit_text.items():
        by_sess[si].append(t)
    first = first.sort_index()
    first["text"] = None
    for si, g in first.groupby("sess"):
        if len(g) != len(by_sess[si]):
            print(f"  session {S[si]['task']} ses-{S[si]['ses']}: unit count {len(g)} != wav groups {len(by_sess[si])}")
            continue
        first.loc[g.index, "text"] = by_sess[si]
    tr = set(first.text[first.split == 0])
    for sp, name in [(1, "val"), (2, "test")]:
        x = first[first.split == sp]
        print(f"{name}: TIMIT/MOCHA units {len(x)}, distinct texts {x.text.nunique()}, texts also in train {x.text.isin(tr).sum()}")

    def ng(t, n=5):
        w = t.split()
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    tr_ng = set().union(*[ng(t) for t in tr])
    for sp, name in [(1, "val"), (2, "test")]:
        x = first[first.split == sp].text.dropna()
        frac = np.mean([len(ng(t) & tr_ng) / max(1, len(ng(t))) for t in x])
        print(f"{name}: mean fraction of 5-grams shared with train TIMIT/MOCHA texts: {frac:.3f}")


if __name__ == "__main__":
    main()
