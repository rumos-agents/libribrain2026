"""Do per-model per-word strengths measured on TRAINING sentences predict them on val+test?

Inputs: analysis/cache/train_per50.npz (Kaggle kernel libribrain-train-export: 17 models on 8 train sessions,
holdout-style sentence chunks) and the pooled val+test exports. Rows inside the 2-fold units (folds_top200) are
dropped: the fold models did not train on them.
Reports: (1) memorisation gap per model (macro top-10 train vs val+test); (2) correlation of per-word AUC advantages
I_train vs I_valtest (all model x word pairs), next to the val+test split-half reliability; (3) weights fitted on
train applied to val+test vs the submitted 6: per-word softmax(k*I_train), one-weight-per-model (Caruana, on train).
Usage: python analysis/train_strengths.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from global_weights import fit_caruana  # noqa: E402
from model_word_luck import ROOT, aucs, lsm, macro  # noqa: E402
from word_disc import N13, N4  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

KS = (0.0, 20.0, 50.0, 100.0, 200.0)


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    names = N13 + N4
    t = np.load(os.path.join(ROOT, os.environ.get("TRAIN_NPZ", "analysis/cache/train_per50.npz")))
    zi = np.load(os.path.join(ROOT, "data/index/index.npz"))
    g = t["gidx"]
    assert (zi["label"][g] == t["label"]).all() and (zi["v50"][g] == t["v50"]).all() and (zi["split"][g] == 0).all()
    fu = np.load(os.path.join(ROOT, "data/index/folds_top200.npz"))["unit"]
    infold = np.isin(zi["unit"][g], fu)
    keep = (t["v50"] >= 0) & ~infold
    print(f"train export: {len(g)} rows, {int((t['v50'] >= 0).sum())} scored, {int(((t['v50'] >= 0) & infold).sum())} "
          f"in fold units dropped -> {int(keep.sum())}")
    yt = t["v50"][keep]
    Lt = np.array([lsm(p.astype(np.float64) - lp)[keep] for p in t["per"]])
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    sc = z["v50"] >= 0
    yv = z["v50"][sc]
    Lv = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    print("macro top-10 train / val+test (gap): " + ", ".join(
        f"{n} {macro(Lt[i], yt):.3f}/{macro(Lv[i], yv):.3f}" for i, n in enumerate(names)))
    print(f"submitted 6 ensemble: train {macro(Lt[:6].mean(0), yt):.3f}, val+test {macro(Lv[:6].mean(0), yv):.3f}")
    At = np.array([aucs(L, yt) for L in Lt])
    Av = np.array([aucs(L, yv) for L in Lv])
    It, Iv = At - At.mean(0), Av - Av.mean(0)
    ok = np.array([(yt == c).sum() >= 15 and (yv == c).sum() >= 15 for c in range(50)])
    r = np.corrcoef(It[:, ok].ravel(), Iv[:, ok].ravel())[0, 1]
    big = np.abs(It[:, ok].ravel()) > np.percentile(np.abs(It[:, ok]), 90)
    rb = np.corrcoef(It[:, ok].ravel()[big], Iv[:, ok].ravel()[big])[0, 1]
    print(f"per-word AUC advantage, train vs val+test: r = {r:+.3f} (top-10% on train: {rb:+.3f}); "
          f"val+test split-half reference r = +0.51")
    for grp, ids in (("full-data 6", range(6)), ("fold models", range(6, 12))):
        ids = list(ids)
        print(f"  within {grp}: r = {np.corrcoef(It[ids][:, ok].ravel(), Iv[ids][:, ok].ravel())[0, 1]:+.3f}")
    E = Lv[:6].mean(0)
    ref = macro(E, yv)
    for pool, tag in ((np.arange(6), "6"), (np.arange(17), "all")):
        for k in KS:
            w = np.exp(k * (It[pool] - It[pool].max(0)))
            w /= w.sum(0)
            S = np.einsum("mc,mnc->nc", w, Lv[pool] - Lv[pool].mean(1, keepdims=True)) + E.mean(0)
            S = np.where(ok[None], S, E)
            print(f"per-word weights from train, pool {tag:>3s} k={k:>4.0f}: val+test {macro(S, yv):.4f} ({macro(S, yv) - ref:+.4f})")
    wc = fit_caruana(Lt, yt)
    print(f"Caruana weights fitted on train: val+test {macro(np.einsum('m,mnc->nc', wc, Lv), yv):.4f} "
          f"({macro(np.einsum('m,mnc->nc', wc, Lv), yv) - ref:+.4f}); weights "
          + ", ".join(f"{names[i]} {wc[i]:.2f}" for i in np.argsort(-wc) if wc[i] > 0))


if __name__ == "__main__":
    main()
