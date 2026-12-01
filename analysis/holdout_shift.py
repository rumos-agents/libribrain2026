"""How does the holdout MEG differ from training/validation MEG? Separately for sentence epochs and isolated words.

All data in the representation the model sees (robust-z per channel; holdout scaled per file as in lb.data).
 1. Epoch processing: per-window channel offsets (|mean|), linear drift slope, and edge/middle std ratio,
    holdout vs identically cut validation windows (Sherlock1 ses-11: sentence-start crops / 1 s word windows).
 2. Recording similarity: correlation between sensor-correlation matrices (off-diagonal) of the holdout and of
    each local training session; reference = session-to-session similarity among training sessions.
 3. Onset alignment: word-onset-locked average response (gradiometers, after per-window baseline), holdout vs
    validation; lag (ms) maximising the correlation of the two averaged spatio-temporal patterns (+ = holdout later).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.data import EvalSet, Index, eval_units, load_holdout  # noqa: E402

SF = 250


def window_stats(X):
    """X: list of (306, T) arrays -> mean |channel offset|, mean |slope| (per s), edge/middle std ratio."""
    off, slope, edge = [], [], []
    for x in X:
        T = x.shape[1]
        t = (np.arange(T) - T / 2) / SF
        off.append(np.abs(x.mean(1)).mean())
        slope.append(np.abs((x * t).sum(1) / (t ** 2).sum()).mean())
        e = int(0.1 * SF)
        mid = x[:, T // 2 - e: T // 2 + e].std(1).mean()
        edge.append(0.5 * (x[:, :e].std(1).mean() + x[:, -e:].std(1).mean()) / mid)
    return np.mean(off), np.mean(slope), np.mean(edge)


def corrmat(x):
    c = np.corrcoef(x)
    return c[np.triu_indices(306, 1)]


def evoked(X, onsets, length=200):
    """Average of windows starting 0.1 s before each onset (onset at sample 25), per-window baseline removed."""
    W = []
    for x, on in zip(X, onsets):
        for o in on:
            a = int(round(o * SF)) - 25
            if a >= 0 and a + length <= x.shape[1]:
                w = x[:, a:a + length]
                W.append(w - w[:, :25].mean(1, keepdims=True))
    return np.mean(W, 0), len(W)


def best_lag(A, B, max_lag=25):
    """Lag (samples) of B relative to A maximising corr of flattened patterns (grads only)."""
    g = np.array([i % 3 != 0 for i in range(306)])
    A, B = A[g], B[g]
    best = (-2, 0)
    for L in range(-max_lag, max_lag + 1):
        a = A[:, max(0, -L): A.shape[1] - max(0, L)]
        b = B[:, max(0, L): B.shape[1] - max(0, -L)]
        r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        best = max(best, (r, L))
    r0 = np.corrcoef(A.ravel(), B.ravel())[0, 1]
    return best[1] * 1000 / SF, best[0], r0


def main():
    mm = os.path.join(ROOT, "data/work/mm")
    train_sids = [f"Sherlock1_ses-{i}_run-1" for i in range(1, 11)]
    sids = train_sids + ["Sherlock1_ses-11_run-2"]
    ns = {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    ix.train_sess_allowed = None
    hold, _ = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    hs, hw = [e["x"] for e in hold[:-92]], [e["x"] for e in hold[-92:]]
    hs_on = [e["q"] for e in hold[:-92]]
    vs_items = eval_units(ix, 1, "sentstart")
    vs_ds = EvalSet(ix, vs_items)
    vs = [vs_ds[i] for i in range(len(vs_ds))]
    vw_ds = EvalSet(ix, eval_units(ix, 1, "word"))
    vw = [vw_ds[i]["x"] for i in range(len(vw_ds))]

    print("1. EPOCH PROCESSING      mean|offset|   mean|slope|/s   edge/middle std")
    for name, X in (("val sentence-start crops", [e["x"] for e in vs]), ("HOLDOUT sentences", hs),
                    ("val 1 s word windows", vw), ("HOLDOUT isolated words", hw)):
        o, s, e = window_stats(X)
        print(f"   {name:26s}   {o:8.3f}      {s:8.3f}        {e:6.3f}")

    print("\n2. RECORDING SIMILARITY (corr of sensor-correlation matrices)")
    mats = {}
    for s in train_sids:
        m = np.load(os.path.join(mm, s + ".npy"), mmap_mode="r")
        mats[s] = corrmat(np.asarray(m[:, ::5], dtype=np.float32))
    names = list(mats)
    tt = [np.corrcoef(mats[a], mats[b])[0, 1] for i, a in enumerate(names) for b in names[i + 1:]]
    print(f"   training session vs training session: mean {np.mean(tt):.3f}  min {np.min(tt):.3f}  max {np.max(tt):.3f}")
    v = np.asarray(np.load(os.path.join(mm, "Sherlock1_ses-11_run-2.npy"), mmap_mode="r")[:, ::5], dtype=np.float32)
    for name, X in (("val session S1-11 (continuous)", v), ("HOLDOUT sentences (concat)", np.concatenate(hs, 1)),
                    ("HOLDOUT isolated (concat)", np.concatenate(hw, 1)),
                    ("val sentence-start crops (concat)", np.concatenate([e["x"] for e in vs], 1))):
        c = corrmat(X)
        r = [np.corrcoef(c, mats[s])[0, 1] for s in names]
        print(f"   {name:34s} vs training sessions: mean {np.mean(r):.3f}  min {np.min(r):.3f}  max {np.max(r):.3f}")

    print("\n3. ONSET ALIGNMENT (word-onset-locked average, grads)")
    Ev, nv = evoked([e["x"] for e in vs], [e["q"] for e in vs])
    Eh, nh = evoked(hs, hs_on)
    lag, r, r0 = best_lag(Ev, Eh)
    print(f"   sentences: val n={nv}, holdout n={nh}: corr at lag 0 = {r0:.3f}; best lag {lag:+.0f} ms (corr {r:.3f})")
    Ew = np.mean([w[:, :200] - w[:, :1].mean(1, keepdims=True) for w in vw], 0)
    Ehw = np.mean([w[:, :200] - w[:, :1].mean(1, keepdims=True) for w in hw], 0)
    lag, r, r0 = best_lag(Ew, Ehw)
    print(f"   isolated words (window from onset): val n={len(vw)}, holdout n={len(hw)}: corr lag 0 = {r0:.3f}; "
          f"best lag {lag:+.0f} ms (corr {r:.3f})")
    # split-half reliability of the val evoked pattern, to judge what a 'good' correlation is
    half = len(vs) // 2
    Ea, _ = evoked([e["x"] for e in vs[:half]], [e["q"] for e in vs[:half]])
    Eb, _ = evoked([e["x"] for e in vs[half:]], [e["q"] for e in vs[half:]])
    lag, r, r0 = best_lag(Ea, Eb)
    print(f"   reference: val split-half (sentences): corr lag 0 = {r0:.3f}; best lag {lag:+.0f} ms")


if __name__ == "__main__":
    main()
