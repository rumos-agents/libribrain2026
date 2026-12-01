"""d'Ascoli reference vs our models on the SAME words: Sherlock1 ses-11 (val in both setups).

d'Ascoli export (val_word_scores.npz: cosine scores over the 47 candidate words present in ses-11, one row per
vocabulary token in session order, 3 s MEG from onset) is aligned to our word index by sequence matching.
Scores, all on the aligned tokens:
  acc10_47 : their metric -- macro (per word, then mean) top-10 among the 47 candidates. Ours at tau = 1.
  pair     : duration-matched pairwise test (analysis/pair_identity.py), prior-free, chance 0.5.
Our models are run locally (CPU) on ses-11 in two modes: 'word' (1 s window, no timing) and 'sentence'
(our standard: chunks of <= 8 words with their onsets, i.e. MEG + sentence timing).
Usage: python analysis/dascoli_compare.py <dascoli val_word_scores.npz> [name=ckpt.pt ...]
"""
import difflib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from lb.common import VOCAB50_NORM, norm_word  # noqa: E402
from lb.common import SFREQ  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import SCORE, predict  # noqa: E402
from pair_identity import features, pair_score  # noqa: E402

SID = "Sherlock1_ses-11_run-2"


def acc10_macro(s, y, cand):
    """Top-10 among the candidate columns only, averaged per true word then over words."""
    sc = s[:, cand]
    pos = {c: i for i, c in enumerate(cand)}
    yi = np.array([pos[v] for v in y])
    rank = (sc > sc[np.arange(len(y)), yi][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in np.unique(y)]))


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    vid = {w.replace("'", ""): i for i, w in enumerate(VOCAB50_NORM)}       # export drops apostrophes: its = it's
    assert len(vid) == 50
    cand = [vid[norm_word(w).replace("'", "")] for w in z["candidates"]]
    S = np.full((len(z["words"]), 50), np.nan)
    S[:, cand] = z["scores"]
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    sid = [i for i, s in enumerate(meta["sessions"]) if s["sid"] == SID][0]
    ixz = np.load(os.path.join(ROOT, "data/index/index.npz"))
    ours = np.nonzero((ixz["sess"] == sid) & (ixz["v50"] >= 0))[0]
    ew = [VOCAB50_NORM[vid[norm_word(w).replace("'", "")]] for w in z["words"]]
    ow = [VOCAB50_NORM[v] for v in ixz["v50"][ours]]
    rows, widx = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ew, ow, autojunk=False).get_opcodes():
        if tag == "equal":
            rows += range(i1, i2)
            widx += list(ours[j1:j2])
    rows, widx = np.array(rows), np.array(widx)
    dur, nxt, unit = features()
    mm = os.path.join(ROOT, "data/work/mm")
    ix = Index(os.path.join(ROOT, "data/index"), {SID: np.load(os.path.join(mm, SID + ".npy"), mmap_mode="r").shape[1]}, mm)
    ix.train_sess_allowed = None
    loaders = {}
    for mode in ("word", "sentence"):
        items = eval_units(ix, 1, mode)
        wi = []
        for sess, t0, t1, sl in items:                                 # queries kept by make_example (6 s cap)
            a = int(round(t0 * SFREQ))
            b = min(int(round(t1 * SFREQ)), a + MAX_T)
            q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
            wi += list(np.arange(sl.start, sl.stop)[q < (b - a) / SFREQ - 0.05])
        wi = np.array(wi)                                              # ALL queries (predict returns every one)
        loaders[mode] = (ix.gidx[wi], items)                         # global rows of index.npz
    shared = np.intersect1d(loaders["word"][0], loaders["sentence"][0])     # tokens in our val units
    shared = shared[ixz["v50"][shared] >= 0]
    keep = ~np.isnan(nxt[widx]) & np.isin(ixz["v50"][widx], cand) & np.isin(widx, shared)
    rows, widx = rows[keep], widx[keep]
    y = ixz["v50"][widx]
    print(f"aligned and scored {len(widx)} of {len(ew)} d'Ascoli tokens ({len(cand)} candidates); "
          f"chance acc10_47 = {10 / len(cand):.3f}")
    rng = np.random.default_rng(0)

    saved = {}

    def report(name, s):
        saved[name] = s
        a = acc10_macro(s, y, cand)
        sc = np.where(np.isnan(s), -1e9, s)
        p, lo, hi, n = pair_score(sc, y, dur[widx], nxt[widx], unit[widx], True, rng, 200)
        print(f"{name:28s} acc10_47 {a:.3f}   pair {p:.3f} [{lo:.3f},{hi:.3f}]  (n pairs {n})", flush=True)

    report("dascoli (3 s, MEG only)", S[rows])
    out = os.environ.get("SAVE_MATS")
    if len(sys.argv) <= 2:
        if out:
            save(out, saved, y, cand, widx)
        return
    cnt = meta["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    loaders = {m: (wi, torch.utils.data.DataLoader(EvalSet(ix, it), batch_size=32, collate_fn=collate))
               for m, (wi, it) in loaders.items()}
    torch.set_num_threads(8)
    for arg in sys.argv[2:]:
        name, p = arg.split("=", 1)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        torch.manual_seed(0)
        m = build_model(ck["cfg"], sd["head.weight"].shape[0])
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
        for mode, (wi, dl) in loaders.items():
            with torch.no_grad():
                lg, yy = predict(m, dl, torch.device("cpu"), False, SCORE, bool(ck["cfg"].get("zero_meg", False)))
            assert len(lg) == len(wi) and (yy == ixz["v50"][wi]).all()
            lg, wi = lg[yy >= 0], wi[yy >= 0]                               # vocabulary-50 tokens only
            pos = {w: i for i, w in enumerate(wi)}
            s = lg[[pos[w] for w in widx]].astype(float) - lp          # tau = 1
            report(f"{name} [{mode}]", s)
    if out:
        save(out, saved, y, cand, widx)
        print(f"saved score matrices -> {out}")


def save(path, saved, y, cand, widx):
    np.savez_compressed(path, names=np.array(list(saved)), mats=np.stack([saved[k] for k in saved]), y=y,
                        cand=np.array(cand), widx=widx)


if __name__ == "__main__":
    main()
