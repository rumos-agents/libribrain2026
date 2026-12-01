"""Does the model get usable MEG signal from the HOLDOUT recordings? (label-free)

For a checkpoint, compare its predictions with the true MEG vs MEG swapped between examples of the same set
(timing/onsets kept), on (a) validation sentence-start crops (Sherlock1 ses-11, local) and (b) holdout sentences,
and the same for isolated words (val 1 s windows vs holdout isolated epochs).
Sensitivity metrics (no labels needed): mean top-10 overlap true-vs-swapped (1 = MEG irrelevant), mean
Jensen-Shannon divergence between the two 50-way distributions, and output entropy. On validation also BAcc@10.
If holdout sensitivity << validation sensitivity, the model does not read the holdout MEG the way it reads training-
like MEG (points to an input mismatch). Also prints input statistics (per-window std, low-frequency power share).
Usage: python analysis/holdout_meg_sensitivity.py <ckpt.pt> [tau]
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import EvalSet, Index, collate, eval_units, load_holdout  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import SCORE, bacc_at_k  # noqa: E402


def predict(model, exs, cond, rng):
    xs = [dict(e) for e in exs]
    if cond == "swapped":
        perm = rng.permutation(len(xs))
        for i, j in enumerate(perm):
            a, b = xs[i]["x"], exs[j]["x"]
            nb = np.zeros_like(a)
            T = min(a.shape[1], b.shape[1])
            nb[:, :T] = b[:, :T]
            xs[i]["x"] = nb
    lgs, ys = [], []
    with torch.no_grad():
        for k in range(0, len(xs), 32):
            bt = collate(xs[k:k + 32])
            if cond == "zero":
                bt["x"] = torch.zeros_like(bt["x"])
            lg = model(bt)[..., SCORE].float()
            m = bt["qmask"]
            lgs.append(lg[m].numpy()); ys.append(bt["v50"][m].numpy())
    return np.concatenate(lgs), np.concatenate(ys)


def sm(lg):
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def metrics(lt, ls, lp, tau):
    a, b = lt - tau * lp, ls - tau * lp
    ta, tb = np.argsort(-a, 1)[:, :10], np.argsort(-b, 1)[:, :10]
    overlap = np.mean([len(set(x) & set(y)) / 10 for x, y in zip(ta, tb)])
    pa, pb = sm(a), sm(b)
    m = 0.5 * (pa + pb)
    js = 0.5 * (pa * np.log(pa / m)).sum(1) + 0.5 * (pb * np.log(pb / m)).sum(1)
    ent = -(pa * np.log(pa)).sum(1).mean()
    return overlap, js.mean(), ent


def stats(exs):
    x = np.concatenate([e["x"] for e in exs], axis=1)
    f = np.abs(np.fft.rfft(x[:, : (x.shape[1] // 250) * 250].reshape(306, -1, 250), axis=-1)) ** 2
    lowshare = f[..., 1:5].sum(-1).mean() / f[..., 1:].sum(-1).mean()       # 1-4 Hz share of power
    return float(np.median(x.std(1))), float(lowshare)


def main():
    ck_path, tau = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    mm = os.path.join(ROOT, "data/work/mm")
    sids = ["Sherlock1_ses-10_run-1", "Sherlock1_ses-11_run-2"]
    ns = {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    ix.train_sess_allowed = None
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    torch.manual_seed(0)
    model = build_model(ck["cfg"], sd["head.weight"].shape[0])
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
    model.eval()
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    rng = np.random.default_rng(0)
    val_sent = [EvalSet(ix, eval_units(ix, 1, "sentstart"))[i] for i in range(len(eval_units(ix, 1, "sentstart")))]
    val_word_items = eval_units(ix, 1, "word")
    val_word = [EvalSet(ix, val_word_items)[i] for i in range(len(val_word_items))]
    hold, n_rows = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    hold_sent, hold_word = hold[:-92], hold[-92:]
    print(f"checkpoint {ck_path} step {ck.get('step')}, tau {tau}")
    print(f"{'set':22s} {'n':>5s} | top10 overlap true~swapped | JS div | entropy (true) | BAcc true / swapped / zero | input std, 1-4Hz share")
    for name, exs, lab in (("val sentences (S1-11)", val_sent, True), ("HOLDOUT sentences", hold_sent, False),
                           ("val isolated (S1-11)", val_word, True), ("HOLDOUT isolated", hold_word, False)):
        lt, y = predict(model, exs, "real", rng)
        ls, _ = predict(model, exs, "swapped", rng)
        lz, _ = predict(model, exs, "zero", rng)
        ov, js, ent = metrics(lt, ls, lp, tau)
        st, low = stats(exs)
        acc = ""
        if lab:
            k = y >= 0
            acc = " / ".join(f"{bacc_at_k(l[k] - tau * lp, y[k], 10)[0]:.3f}" for l in (lt, ls, lz))
        print(f"{name:22s} {len(lt):5d} |          {ov:.3f}            | {js:.3f}  |     {ent:.2f}       | {acc:24s} | {st:.3f}, {low:.3f}")


if __name__ == "__main__":
    main()
