"""MEG gain beyond word duration, over training: for each saved val_preds_steps/step*.npz of a run, BAcc@10 of
the MEG isolated-word decoder, of a duration-only GBM, and of their LLR fusion (MEG+duration) on val_word.
Fusion minus duration-only = information the MEG decoder adds beyond word length.
Usage: python analysis/duration_curve.py <run_dir> [tau]"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import Index  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402
from duration_vs_meg import feats, lsm  # noqa: E402


def main():
    run, tau = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.75
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    ns = {s["sid"]: (0 if s["part"] == "test" else 10 ** 9) for s in meta["sessions"]}
    z = Index(os.path.join(ROOT, "data/index"), ns, os.path.join(ROOT, "data/work/mm")).w
    F, _ = feats(z)
    v = z["v50"].astype(int)
    tri = np.nonzero((z["split"] == 0) & (v >= 0))[0]
    tri = np.random.default_rng(0).choice(tri, min(150000, len(tri)), replace=False)
    D = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(F[tri], v[tri])
    cnt = meta["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    cache = {}
    print(f"tau {tau}:  step | MEG   duration-only   MEG+duration   (fusion - duration = MEG beyond length)")
    for p in sorted(glob.glob(os.path.join(run, "val_preds_steps", "step*.npz"))):
        q = np.load(p)
        if "val_word_widx" not in q.files:
            continue
        w, lm, y = q["val_word_widx"], lsm(q["val_word_logits"]), q["val_word_y"].astype(int)
        assert (v[w] == y).all(), "index mismatch (run used a different index?)"
        key = len(w)
        if key not in cache:
            P = np.full((len(w), 50), 1e-9)
            P[:, D.classes_] = D.predict_proba(F[w])
            cache[key] = np.log(P)
        ld = cache[key]
        a = bacc_at_k(lm - tau * lp, y, 10)[0]
        b = bacc_at_k(ld - tau * lp, y, 10)[0]
        c = bacc_at_k((lm - lp) + (ld - lp) + (1 - tau) * lp, y, 10)[0]
        print(f"        {int(q['step']):6d} | {a:.3f}   {b:.3f}           {c:.3f}          {c - b:+.3f}")


if __name__ == "__main__":
    main()
