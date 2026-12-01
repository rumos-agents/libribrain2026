"""Timing-only baseline WITHOUT any MEG or neural net: gradient boosting on word-timing features that the
holdout also exposes (onsets of all words in a sentence + the last word's end via the 1 s tail).

Unit of evaluation = val 'sentstart' chunks (first <= 9 words of each val unit), scored with BAcc@10 over
the 50 words, like lb.train. Features per word (inside its chunk):
  gap to next onset (last word: its own duration, = what the holdout's crop end reveals), gap from previous
  onset, the same two for the neighbours, position, chunk length, relative position.
Trained on train-split sentstart chunks; prior removed post hoc (tau 0 / 0.5 / 1).
"""
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.train import bacc_at_k  # noqa: E402


def chunks(z, split):
    """Yield (word indices) of the first <= 9 words of each unit of the split."""
    u = z["unit"]
    starts = np.r_[0, np.nonzero(np.diff(u))[0] + 1]
    lens = np.diff(np.r_[starts, len(u)])
    for st, ln in zip(starts, lens):
        if z["split"][st] == split:
            yield np.arange(st, st + min(ln, 9))


def feats(z, idx):
    on, du = z["onset"][idx], z["dur"][idx]
    n = len(idx)
    nxt = np.r_[np.diff(on), du[-1]]              # gap to next onset; last word: own duration
    prv = np.r_[np.nan, np.diff(on)]
    F = []
    for i in range(n):
        F.append([nxt[i], prv[i], nxt[i - 1] if i > 0 else np.nan, nxt[i + 1] if i + 1 < n else np.nan,
                  i, n, i / max(1, n - 1), float(i == n - 1)])
    return np.array(F, dtype=np.float32)


def build(z, split):
    X, y = [], []
    for idx in chunks(z, split):
        F = feats(z, idx)
        v = z["v50"][idx]
        m = v >= 0
        X.append(F[m]); y.append(v[m])
    return np.concatenate(X), np.concatenate(y).astype(int)


def main():
    z = dict(np.load(os.path.join(ROOT, "data/index/index.npz")))
    t = time.time()
    Xtr, ytr = build(z, 0)
    Xva, yva = build(z, 1)
    print(f"train words {len(ytr)}, val words {len(yva)} ({len(np.unique(yva))} classes); features {Xtr.shape[1]}")
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, early_stopping=True,
                                         validation_fraction=0.1, random_state=0)
    clf.fit(Xtr, ytr)
    P = np.full((len(yva), 50), 1e-9)
    P[:, clf.classes_] = clf.predict_proba(Xva)
    lg = np.log(P)
    prior = np.bincount(ytr, minlength=50) + 1.0
    lp = np.log(prior / prior.sum())
    for tau in (0.0, 0.5, 1.0):
        print(f"timing-only GBM, val sentstart BAcc@10 tau{tau}: {bacc_at_k(lg - tau * lp, yva, 10)[0]:.3f}  "
              f"@1: {bacc_at_k(lg - tau * lp, yva, 1)[0]:.3f}")
    # ablation: position/length only (no durations)
    clf2 = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr[:, 4:], ytr)
    P2 = np.full((len(yva), 50), 1e-9)
    P2[:, clf2.classes_] = clf2.predict_proba(Xva[:, 4:])
    print(f"position/length only, tau1: {bacc_at_k(np.log(P2) - lp, yva, 10)[0]:.3f}")
    clf3 = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr[:, :1], ytr)
    P3 = np.full((len(yva), 50), 1e-9)
    P3[:, clf3.classes_] = clf3.predict_proba(Xva[:, :1])
    print(f"own duration (gap to next) only, tau1: {bacc_at_k(np.log(P3) - lp, yva, 10)[0]:.3f}")
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
