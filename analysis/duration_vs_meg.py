"""Is the 'isolated-word' MEG decoder just reading word duration?

On the val isolated-word set (val_word: 1 s window per competition word, cut from continuous speech):
  D  = duration-only model: gradient boosting on [gap to next onset, own aligned duration, gap from previous
       onset] (no MEG), trained on train-split competition words, prior removed post hoc.
  M  = MEG decoder predictions (val_word logits of a trained model, aligned by word index).
Report BAcc@10 of D, M and the LLR fusion M + D; and M within duration-matched bins (words whose next onset
falls in the same narrow gap bin), where duration cannot explain anything.
Usage: python analysis/duration_vs_meg.py <val_preds_with_widx.npz>
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def feats(z):
    on, du, u = z["onset"], z["dur"], z["unit"]
    same_next = np.r_[u[1:] == u[:-1], False]
    same_prev = np.r_[False, u[1:] == u[:-1]]
    nxt = np.where(same_next, np.r_[np.diff(on), 0.0], 3.0)        # gap to next onset (3 s if none)
    prv = np.where(same_prev, np.r_[0.0, np.diff(on)], 3.0)
    return np.stack([np.minimum(nxt, 3.0), du, np.minimum(prv, 3.0)], 1).astype(np.float32), nxt


def main():
    from lb.data import Index                      # widx refer to the FILTERED index (as in add_widx.py)
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    ns = {s["sid"]: (0 if s["part"] == "test" else 10 ** 9) for s in meta["sessions"]}
    z = Index(os.path.join(ROOT, "data/index"), ns, os.path.join(ROOT, "data/work/mm")).w
    F, nxt = feats(z)
    v = z["v50"].astype(int)
    tr = (z["split"] == 0) & (v >= 0)
    rng = np.random.default_rng(0)
    tri = np.nonzero(tr)[0]
    tri = rng.choice(tri, min(150000, len(tri)), replace=False)
    D = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(F[tri], v[tri])
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    p = np.load(sys.argv[1])
    w, lm, y = p["val_word_widx"], lsm(p["val_word_logits"]), p["val_word_y"].astype(int)
    assert (v[w] == y).all()
    PD = np.full((len(w), 50), 1e-9)
    PD[:, D.classes_] = D.predict_proba(F[w])
    ld = np.log(PD)
    print(f"val isolated words n={len(y)}")
    for t in (0.5, 0.75, 1.0):
        print(f" tau{t}: duration-only {bacc_at_k(ld - t * lp, y, 10)[0]:.3f}   MEG {bacc_at_k(lm - t * lp, y, 10)[0]:.3f}   "
              f"MEG+duration (LLR) {bacc_at_k((lm - lp) + (ld - lp) + (1 - t) * lp, y, 10)[0]:.3f}")
    # within narrow next-onset-gap bins duration carries ~no information: is MEG still above chance there?
    g = nxt[w]
    bins = np.quantile(g, np.linspace(0, 1, 11))
    hits, hits_d, n_tot = [], [], 0
    print(" MEG vs duration within next-onset-gap deciles (tau 0.75, BAcc@10 over classes present in the bin):")
    for i in range(10):
        m = (g >= bins[i]) & (g <= bins[i + 1])
        if m.sum() < 100:
            continue
        a = bacc_at_k(lm[m] - 0.75 * lp, y[m], 10)[0]
        b = bacc_at_k(ld[m] - 0.75 * lp, y[m], 10)[0]
        hits.append(a); hits_d.append(b)
        print(f"   gap {bins[i]:.2f}-{bins[i+1]:.2f}s n={m.sum():4d} classes={len(np.unique(y[m])):2d}: MEG {a:.3f}  duration-only {b:.3f}")
    print(f" mean over deciles: MEG {np.mean(hits):.3f}, duration-only {np.mean(hits_d):.3f}")


if __name__ == "__main__":
    main()
