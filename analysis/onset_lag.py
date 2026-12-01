"""Onset alignment of holdout sentence words, wide search.

(a) Word-onset-locked average (all words), lag search +-1 s, holdout vs validation (grads).
(b) First word of each sentence only (strong auditory onset response after silence): global field power (GFP)
    time course and its peak latency, holdout vs validation sentence-start crops; plus lag maximising pattern corr.
(c) Same for every word position k = 0..3, to see whether the misalignment grows along the sentence.
Positive lag = holdout response occurs LATER than validation relative to the given onset.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.data import EvalSet, Index, eval_units, load_holdout  # noqa: E402

SF = 250
PRE, LEN = 50, 300            # 0.2 s before onset, 1.2 s window
G = np.array([i % 3 != 0 for i in range(306)])


def epochs(X, onsets, positions=None):
    W = []
    for x, on in zip(X, onsets):
        for k, o in enumerate(on):
            if positions is not None and k not in positions:
                continue
            a = int(round(o * SF)) - PRE
            if a >= 0 and a + LEN <= x.shape[1]:
                w = x[:, a:a + LEN]
                W.append(w - w[:, :PRE].mean(1, keepdims=True))
    return np.array(W)


def lag_search(A, B, max_lag):
    best = (-2, 0)
    for L in range(-max_lag, max_lag + 1):
        a = A[G][:, max(0, -L): A.shape[1] - max(0, L)]
        b = B[G][:, max(0, L): B.shape[1] - max(0, -L)]
        if a.shape[1] < 50:
            continue
        best = max(best, (np.corrcoef(a.ravel(), b.ravel())[0, 1], L))
    return best[1] * 1000 / SF, best[0]


def gfp(E):
    return np.sqrt((E[G] ** 2).mean(0))


def pad_first(X, on):
    """Holdout sentences start at the first word (onset ~0) -> no pre-onset baseline; prepend zeros."""
    return [np.concatenate([np.zeros((306, PRE), np.float32), x], 1) for x in X], [np.asarray(o) + PRE / SF for o in on]


def main():
    mm = os.path.join(ROOT, "data/work/mm")
    sids = ["Sherlock1_ses-10_run-1", "Sherlock1_ses-11_run-2"]
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}, mm)
    ix.train_sess_allowed = None
    hold, _ = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    hs, hon = [e["x"] for e in hold[:-92]], [e["q"] for e in hold[:-92]]
    # validation: sentence-start units, cut with 0.2 s pre-onset context from the continuous recording
    items = eval_units(ix, 1, "sentstart")
    vx, von = [], []
    m = ix.memmap(items[0][0])
    for sess, t0, t1, sl in items:
        a = int(round((t0 - PRE / SF) * SF))
        b = int(round(t1 * SF))
        if a < 0:
            continue
        vx.append(np.asarray(m[:, a:b], dtype=np.float32))
        von.append(ix.w["onset"][sl] - t0 + PRE / SF)
    hx, hon2 = pad_first(hs, hon)
    print("(a) all words, lag search +-1 s")
    Ev, Eh = epochs(vx, von).mean(0), epochs(hx, hon2).mean(0)
    lag, r = lag_search(Ev, Eh, 250)
    print(f"    best lag {lag:+.0f} ms, corr {r:.3f}")
    print("(b/c) by word position: GFP peak latency (ms after onset, 50-400 ms) and pattern lag")
    for k in range(4):
        Wv, Wh = epochs(vx, von, {k}), epochs(hx, hon2, {k})
        if len(Wv) < 20 or len(Wh) < 20:
            continue
        Ev, Eh = Wv.mean(0), Wh.mean(0)
        gv, gh = gfp(Ev), gfp(Eh)
        sl = slice(PRE + 12, PRE + 100)
        pv = (np.argmax(gv[sl]) + 12) * 1000 / SF
        ph = (np.argmax(gh[sl]) + 12) * 1000 / SF
        lag, r = lag_search(Ev, Eh, 125)
        print(f"    word {k}: n val {len(Wv):4d} hold {len(Wh):4d} | GFP peak val {pv:4.0f} ms, holdout {ph:4.0f} ms | "
              f"pattern lag {lag:+5.0f} ms (corr {r:.3f})")
    print("    GFP time course (first word, every 40 ms from -200 ms):")
    Wv, Wh = epochs(vx, von, {0}), epochs(hx, hon2, {0})
    gv, gh = gfp(Wv.mean(0)), gfp(Wh.mean(0))
    for t in range(0, LEN, 10):
        print(f"      {(t - PRE) * 4:5d} ms  val {gv[t]:.3f}  holdout {gh[t]:.3f}")


if __name__ == "__main__":
    main()
