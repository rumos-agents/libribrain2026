"""SimpleB2T-style evidence next to our joint ensemble, on NATURAL validation sentences (holdout-like rows).

score(w) = J(w) + wI * I(w) + wD * D(w) + beta * C(w)      (all 50-way, per scored row)
  J : joint 6-model ensemble, prior-corrected log-probs (tau 1)              [analysis/cache/natval_ens6_50.npz]
  I : isolated decoder (local 1 s window model, best ckpt), prior-corrected  [computed here, same rows]
  D : word-length evidence log P(gap to next onset | w), per-word Gaussian KDE fitted on TRAIN words;
      0 for the last word of each chunk (as on the holdout, where the next onset is unknown)
  C : masked-LM context, neighbours sampled from the joint model's top-20 (S samples), frequency-corrected
Weights by 2-fold cross-validation over chunks (20 random splits); reported: cross-validated macro top-10 of
nested models J, J+I, J+I+D, J+I+D+C and the paired bootstrap SD of the last increment (the LM question).
Usage: python analysis/combo_iso_lm.py <isolated ckpt> [S]
"""
import itertools
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from lb.common import SFREQ, VOCAB50_NORM  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import predict  # noqa: E402
from mlm_rescore import Ctx, lsm, sampled_ctx  # noqa: E402

SIDS = ["Sherlock1_ses-11_run-2", "TheMoth_ses-29_run-1"]
GRID_I, GRID_D, GRID_B = (0, .25, .5, .75, 1.0), (0, .25, .5, 1.0), (0, .05, .1, .2, .3)


def acc10(s, y):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in np.unique(y)]))


def main():
    ck_path = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    cnt = meta["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp50 = np.log(f / f.sum())
    nv = np.load(os.path.join(ROOT, "analysis/cache/natval_ens6_50.npz"))
    J, lens, lab = nv["logp"], nv["lens"], nv["label"]
    full = np.load(os.path.join(ROOT, "analysis/cache/holdout_fullhead_ens6.npz"))["val"]
    # rows (same construction as moses_check / mlm_rescore.val_groups)
    mm = os.path.join(ROOT, "data/work/mm")
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1]
                                                 for s in SIDS}, mm)
    ix.train_sess_allowed = None
    items = eval_units(ix, 1, "sentence")
    wi, last = [], []
    for sess, t0, t1, sl in items:
        a = int(round(t0 * SFREQ))
        b = min(int(round(t1 * SFREQ)), a + MAX_T)
        q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
        kept = np.arange(sl.start, sl.stop)[q < (b - a) / SFREQ - 0.05]
        wi += list(kept)
        last += [False] * (len(kept) - 1) + [True]
    wi, last = np.array(wi), np.array(last)
    assert len(wi) == len(J) == lens.sum()
    # I: isolated model on the same crops (its window is cut at the crop end, as on the holdout)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    torch.manual_seed(0)
    m = build_model(ck["cfg"], sd["head.weight"].shape[0])
    m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
    torch.set_num_threads(10)
    dl = torch.utils.data.DataLoader(EvalSet(ix, items), batch_size=32, collate_fn=collate)
    with torch.no_grad():
        li, _ = predict(m, dl, torch.device("cpu"), False, slice(0, 50))
    assert len(li) == len(J)
    I = lsm(li.astype(np.float64) - lp50)
    # D: gap to next onset (within the chunk), KDE per word on train words; 0 for chunk-final words
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    on, sess, v50, split = z["onset"].astype(float), z["sess"], z["v50"], z["split"]
    nxt = np.full(len(on), np.nan)
    same = sess[1:] == sess[:-1]
    nxt[:-1][same] = on[1:][same] - on[:-1][same]
    gi = ix.gidx[wi]
    gap = nxt[gi]
    rng = np.random.default_rng(1)
    D = np.zeros((len(J), 50))
    have = ~last & ~np.isnan(gap)
    for c in range(50):
        tr = np.nonzero((v50 == c) & (split == 0) & ~np.isnan(nxt) & (nxt < 3))[0]
        tr = rng.choice(tr, min(3000, len(tr)), replace=False)
        d2 = ((gap[have][:, None] - nxt[tr][None]) / 0.02) ** 2
        D[have, c] = np.log(np.exp(-0.5 * d2).mean(1) + 1e-12)
    D[have] = lsm(D[have])
    # C: masked-LM context with neighbours from the joint ensemble, on scored rows only
    sc = lab >= 0
    y = lab[sc]
    C = np.zeros((len(J), 50))
    C[sc] = sampled_ctx(Ctx(), full, lens, meta["vocab"], sc, S, 20)
    C[sc] -= C[sc].mean(0)
    Js, Is, Ds, Cs = J[sc], I[sc], D[sc], C[sc]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    print(f"rows {len(J)}, scored {sc.sum()}; alone: J {acc10(Js, y):.3f}  I {acc10(Is, y):.3f}  "
          f"D {acc10(Ds, y):.3f} (D informative on {have[sc].mean():.2f} of scored rows)  C {acc10(Cs, y):.3f}", flush=True)
    models = {"J": ((0,), (0,), (0,)), "J+I": (GRID_I, (0,), (0,)), "J+I+D": (GRID_I, GRID_D, (0,)),
              "J+I+D+C": (GRID_I, GRID_D, GRID_B)}
    rs = np.random.default_rng(0)
    splits = [rs.random(len(lens)) < 0.5 for _ in range(20)]
    res = {}
    for name, (gI, gD, gB) in models.items():
        cv, picks = [], []
        for h in splits:
            A = h[grp]
            for tr_, te_ in ((A, ~A), (~A, A)):
                best = max(itertools.product(gI, gD, gB),
                           key=lambda p: acc10(Js[tr_] + p[0] * Is[tr_] + p[1] * Ds[tr_] + p[2] * Cs[tr_], y[tr_]))
                cv.append(acc10(Js[te_] + best[0] * Is[te_] + best[1] * Ds[te_] + best[2] * Cs[te_], y[te_]))
                picks.append(best)
        res[name] = np.array(cv)
        print(f"  {name:8s}: cross-validated top-10 {np.mean(cv):.3f}   typical weights (wI, wD, beta) "
              f"{max(set(picks), key=picks.count)}", flush=True)
    inc = res["J+I+D+C"] - res["J+I+D"]
    print(f"LM increment over J+I+D: {inc.mean():+.3f} (sd over splits {inc.std():.3f});  "
          f"J+I+D over J: {(res['J+I+D'] - res['J']).mean():+.3f}")


if __name__ == "__main__":
    main()
