"""Where does the sentence-mode memorisation sit: timing or MEG?

Evaluate one checkpoint on TRAINING sentences (Sherlock1 ses-1..10) and VALIDATION sentences (Sherlock1 ses-11),
sentence-start crops (val_sentstart format), under three input conditions:
  real    : true MEG
  zero    : MEG zeroed (timing/onsets only)
  swapped : MEG taken from a different sentence of the same split (same crop length, cropped/padded), so timing is
            the true one but the MEG belongs to other words
BAcc@10 over the 50 words (tau as given). If train >> val persists under 'zero'/'swapped', the model memorised the
training sentences' timing/structure; if the train advantage disappears without the true MEG, it memorised MEG.
Usage: python analysis/memo_source.py <ckpt.pt> [tau]
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import SCORE, bacc_at_k  # noqa: E402


def run(model, ds, cond, rng):
    xs = [ds[i] for i in range(len(ds))]
    if cond == "swapped":
        perm = rng.permutation(len(xs))
        for i, j in enumerate(perm):
            a, b = xs[i]["x"], xs[j]["x"]
            T = a.shape[1]
            nb = np.zeros_like(a)
            nb[:, :min(T, b.shape[1])] = b[:, :T]
            xs[i] = dict(xs[i], x=nb)
    out_l, out_y = [], []
    with torch.no_grad():
        for k in range(0, len(xs), 32):
            bt = collate(xs[k:k + 32])
            if cond == "zero":
                bt["x"] = torch.zeros_like(bt["x"])
            lg = model(bt)[..., SCORE].float()
            m = bt["qmask"]
            out_l.append(lg[m].numpy()); out_y.append(bt["v50"][m].numpy())
    lg, y = np.concatenate(out_l), np.concatenate(out_y)
    keep = y >= 0
    return lg[keep], y[keep]


def main():
    ck_path = sys.argv[1]
    tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    mm = os.path.join(ROOT, "data/work/mm")
    sids = [f"Sherlock1_ses-{i}_run-1" for i in range(1, 11)] + ["Sherlock1_ses-11_run-2"]
    ns = {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    ix.train_sess_allowed = None
    ck = torch.load(ck_path, map_location="cpu")
    sd = ck["model"]
    torch.manual_seed(0)
    model = build_model(ck["cfg"], sd["head.weight"].shape[0])
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
    model.eval()
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    rng = np.random.default_rng(0)
    print(f"checkpoint step {ck.get('step')}, tau {tau}")
    print(f"{'split':6s} {'n words':>8s} | {'real MEG':>9s} {'MEG zeroed':>11s} {'MEG swapped':>12s}")
    res = {}
    for split, name in ((0, "train"), (1, "val")):
        items = eval_units(ix, split, "sentstart", max_units=600 if split == 0 else None, seed=1)
        ds = EvalSet(ix, items)
        row = []
        for cond in ("real", "zero", "swapped"):
            lg, y = run(model, ds, cond, rng)
            row.append(bacc_at_k(lg - tau * lp, y, 10)[0])
        res[name] = row
        print(f"{name:6s} {len(y):8d} | {row[0]:9.3f} {row[1]:11.3f} {row[2]:12.3f}")
    print(f"{'gap':6s} {'':8s} | {res['train'][0]-res['val'][0]:+9.3f} {res['train'][1]-res['val'][1]:+11.3f} "
          f"{res['train'][2]-res['val'][2]:+12.3f}")


if __name__ == "__main__":
    main()
