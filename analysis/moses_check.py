"""Do holdout sentences contain words outside the 50 competition words (e.g. Moses-only words)?

Full 2001-way outputs (mean log-softmax of several models, no prior correction) on
  (a) validation sentence rows (Sherlock1 ses-11 + TheMoth 29, all words, sentence mode), split by true word:
      competition word / Moses-only word (27 in our head) / other word;
  (b) the 868 holdout sentence rows (and the 92 isolated rows).
Statistics per row: Moses mass = summed probability on the 27 Moses-only head words; top-1 is a Moses-only word;
top-1 is a non-competition word. If holdout rows were competition words only, their statistics should resemble
validation competition-word rows; a mixture with Moses words shows up as an excess.
Usage: python analysis/moses_check.py ckpt1 [ckpt2 ...]
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import SFREQ, VOCAB50_NORM  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units, load_holdout  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import predict  # noqa: E402

SIDS = ["Sherlock1_ses-11_run-2", "TheMoth_ses-29_run-1"]


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def stats(lp, moses_ids, comp_ids, name):
    p = np.exp(lp)
    mass = p[:, moses_ids].sum(1)
    top = lp.argmax(1)
    t_m = np.isin(top, moses_ids).mean()
    t_nc = (~np.isin(top, comp_ids)).mean()
    q = np.percentile(mass, [50, 90, 99])
    print(f"{name:34s} n {len(lp):5d} | Moses mass median {q[0]:.3f} p90 {q[1]:.3f} p99 {q[2]:.3f} | "
          f"rows >0.3: {(mass > 0.3).mean():.3f} | top1 Moses {t_m:.3f} | top1 non-competition {t_nc:.3f}")
    return mass


def main():
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    vid = {w: i for i, w in enumerate(meta["vocab"])}
    moses = open(os.path.join(ROOT, "data/moses-vocabulary.csv")).read().strip().split(",")
    moses_ids = np.array([vid[m] for m in moses if m not in VOCAB50_NORM and m in vid])
    comp_ids = np.arange(50)
    mm = os.path.join(ROOT, "data/work/mm")
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1]
                                                 for s in SIDS}, mm)
    ix.train_sess_allowed = None
    items = eval_units(ix, 1, "sentence")
    wi = []
    for sess, t0, t1, sl in items:                                   # queries kept by make_example (6 s cap)
        a = int(round(t0 * SFREQ))
        b = min(int(round(t1 * SFREQ)), a + MAX_T)
        q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
        wi += list(np.arange(sl.start, sl.stop)[q < (b - a) / SFREQ - 0.05])
    lab = ix.w["label"][np.array(wi)]
    vdl = torch.utils.data.DataLoader(EvalSet(ix, items), batch_size=32, collate_fn=collate)
    hx, n_rows = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    hdl = torch.utils.data.DataLoader(hx, batch_size=16, collate_fn=collate, shuffle=False)
    torch.set_num_threads(10)
    V, H = [], []
    for p in sys.argv[1:]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        torch.manual_seed(0)
        m = build_model(ck["cfg"], sd["head.weight"].shape[0])
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
        with torch.no_grad():
            lv, _ = predict(m, vdl, torch.device("cpu"), False, slice(None))
            lh, _ = predict(m, hdl, torch.device("cpu"), False, slice(None))
        assert len(lv) == len(lab) and len(lh) == n_rows
        V.append(lsm(lv.astype(np.float64)))
        H.append(lsm(lh.astype(np.float64)))
        print(f"  ran {p}", flush=True)
    lv, lh = lsm(np.mean(V, 0)), lsm(np.mean(H, 0))
    is_comp = lab < 50
    is_mos = np.isin(lab, moses_ids)
    print(f"Moses-only words in our head: {len(moses_ids)}; validation rows: competition {is_comp.sum()}, "
          f"Moses-only {is_mos.sum()}, other {(~is_comp & ~is_mos).sum()}")
    stats(lv[is_comp], moses_ids, comp_ids, "val: true = competition word")
    stats(lv[is_mos], moses_ids, comp_ids, "val: true = Moses-only word")
    stats(lv[~is_comp & ~is_mos], moses_ids, comp_ids, "val: true = other word")
    stats(lh[:868], moses_ids, comp_ids, "HOLDOUT sentence rows")
    stats(lh[868:], moses_ids, comp_ids, "HOLDOUT isolated rows")
    from collections import Counter
    vocab = meta["vocab"] + ["<rare>"]
    def top(lpx, name, k=18):
        c = Counter(vocab[i] for i in lpx.argmax(1))
        conf = np.exp(lpx.max(1))
        print(f"{name}: median top-1 prob {np.median(conf):.3f}; most frequent top-1: " +
              ", ".join(f"{w} {n / len(lpx):.2f}" for w, n in c.most_common(k)))
    top(lv[is_comp], "val competition rows")
    top(lv[~is_comp], "val non-competition rows")
    top(lh[:868], "HOLDOUT sentence rows")
    np.savez_compressed(os.path.join(ROOT, "analysis/cache/holdout_fullhead_ens6.npz"), holdout=lh, val=lv, val_label=lab)


if __name__ == "__main__":
    main()
