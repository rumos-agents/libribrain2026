"""Map word indices of a FILTERED lb.data.Index back to rows of the global data/index/index.npz.

lb.data.Index drops words outside the loaded recordings (unloaded sessions, onset < 0, or ending past the end of
the recording) and renumbers the rest, so a widx saved in val_preds is NOT a row of index.npz. Local scripts use
Index.gidx directly. For widx saved by Kaggle runs the recording lengths are unknown, so the mapping is recovered
from structure + labels: words are only dropped at the start/end of a session, hence global = local + O with O
constant within a session and non-decreasing. Tokens are processed in local order in session blocks: for the next
unassigned token the smallest extra offset d >= 0 is found such that EVERY token of the block (all tokens whose
global row falls in the same session) matches its label; then O += d. Optional extra check: stored corpus.

Self-test (known answer): python analysis/widx_global.py -- filtered Index from the local sessions; local indices
of val+train tokens are mapped with to_global and compared with Index.gidx.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_BLOCK = 8          # a block this small could match by chance at a wrong offset -> also check the next block


def _corpus_of(task):
    return "Sherlock" if task.startswith("Sherlock") else task


def to_global(widx, y, corpus=None, max_extra=200000):
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    v50, sess = z["v50"], z["sess"]
    n = len(v50)
    s_end = np.r_[np.nonzero(sess[1:] != sess[:-1])[0] + 1, n]          # exclusive end row per session run
    end_of = np.empty(n, np.int64)
    start = 0
    for e in s_end:
        end_of[start:e] = e
        start = e
    order = np.argsort(widx, kind="stable")
    w, yy = widx[order], y[order]
    g = np.empty(len(w), np.int64)

    def block(t, O):
        """tokens t..u-1 whose global rows lie in the session of token t; None if out of range."""
        g0 = w[t] + O
        if g0 >= n:
            return None
        u = t + np.searchsorted(w[t:] + O, end_of[g0], side="left")
        return u if (v50[w[t:u] + O] == yy[t:u]).all() else None

    O, t = 0, 0
    while t < len(w):
        for d in range(max_extra):
            u = block(t, O + d)
            if u is None:
                continue
            if u - t < MIN_BLOCK:
                # small block: may be a chance match at the tail of an earlier session -> prefer a larger offset
                # whose block (same first token) is bigger and matches fully
                for d2 in range(d + 1, d + 20000):
                    u2 = block(t, O + d2)
                    if u2 is not None and u2 - t > u - t:
                        d, u = d2, u2
                        break
            break
        else:
            raise ValueError(f"no offset for token {t} (local {w[t]})")
        O += d
        g[t:u] = w[t:u] + O
        t = u
    out = np.empty_like(widx)
    out[order] = g
    assert (v50[out] == y).all(), "label mismatch after mapping"
    if corpus is not None:
        meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
        cs = np.array([_corpus_of(s["task"]) for s in meta["sessions"]])[sess[out]]
        assert (cs == corpus).all(), f"corpus mismatch {np.mean(cs != corpus):.3f}"
    return out


def selftest():
    import sys
    sys.path.insert(0, ROOT)
    from lb.data import Index, eval_units
    mm = os.path.join(ROOT, "data/work/mm")
    sids = [f[:-4] for f in os.listdir(mm) if not f.startswith("sub-")]
    ns = {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    ix.train_sess_allowed = None
    items = eval_units(ix, 1, "word") + eval_units(ix, 0, "word")
    local = np.array([it[3].start for it in items])
    y = ix.w["v50"][local]
    g = to_global(local, y)
    truth = ix.gidx[local]
    print(f"self-test: {len(local)} tokens; local == global for {(local == truth).mean():.3f}; "
          f"mapped == true global row for {(g == truth).mean():.4f}")
    assert (g == truth).all()


if __name__ == "__main__":
    selftest()
