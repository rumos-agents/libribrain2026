"""Word identity beyond duration: duration-matched pairwise discrimination.

For every pair of val tokens (i, j) with different labels (a = y_i, b = y_j) whose own duration differs by at most
DUR_TOL (5 ms) and whose gap to the next word onset differs by at most GAP_TOL (8 ms; at 20/30 ms a strong
duration-only KDE decoder still scored 0.565, at 5/8 ms exactly 0.500), the model "tells them apart" if
    (s_i[a] - s_i[b]) > (s_j[a] - s_j[b])
with s = logits over the 50 words. Label priors cancel in this difference, so no tau is involved. Chance = 0.5;
a decoder that only knows duration/next-onset gap stays near 0.5 on matched pairs. The unmatched value (all
pairs with different labels) is printed for reference. 95% CI: bootstrap over sentences/units (cluster).
Sherlock rows are dropped so that all runs (incl. broad-trained ones) are scored on the same tokens.
Usage: python analysis/pair_identity.py [name=path_with_widx.npz ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from widx_global import to_global  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUR_TOL = float(os.environ.get("DUR_TOL", 0.005))
GAP_TOL = float(os.environ.get("GAP_TOL", 0.008))
N_BOOT = int(os.environ.get("N_BOOT", 300))


def features():
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    sess, on, dur, unit = z["sess"], z["onset"].astype(float), z["dur"].astype(float), z["unit"]
    nxt = np.full(len(on), np.nan)
    same = sess[1:] == sess[:-1]
    nxt[:-1][same] = on[1:][same] - on[:-1][same]
    return dur, nxt, unit


def duration_logits(w, dur, nxt, n_per=1500, bw=(0.012, 0.018)):
    """log p(dur, next gap | word) from a Gaussian KDE over train-split tokens of each word (known-answer check:
    knows ONLY duration and next-onset gap). w: rows of index.npz."""
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    rng = np.random.default_rng(1)
    f = np.c_[dur[w], np.nan_to_num(nxt[w], nan=1.0)]
    out = np.zeros((len(w), 50))
    for c in range(50):
        tr = np.nonzero((z["v50"] == c) & (z["split"] == 0) & ~np.isnan(nxt))[0]
        tr = rng.choice(tr, min(n_per, len(tr)), replace=False)
        ft = np.c_[dur[tr], nxt[tr]]
        d2 = (((f[:, None, :] - ft[None]) / np.array(bw)) ** 2).sum(-1)
        out[:, c] = np.log(np.exp(-0.5 * d2).mean(1) + 1e-12)
    return out


def pair_score(s, y, d, g, cl, matched, rng, n_boot=N_BOOT):
    n = len(y)
    i, j = np.triu_indices(n, 1)
    ok = y[i] != y[j]
    if matched:
        ok &= (np.abs(d[i] - d[j]) <= DUR_TOL) & (np.abs(g[i] - g[j]) <= GAP_TOL)
    i, j = i[ok], j[ok]
    a, b = y[i], y[j]
    win = ((s[i, a] - s[i, b]) - (s[j, a] - s[j, b]))
    hit = (win > 0) + 0.5 * (win == 0)
    est = hit.mean()
    _, ci_i = np.unique(cl[i], return_inverse=True)
    uc, inv = np.unique(cl, return_inverse=True)
    boots = []
    for _ in range(n_boot):                                   # cluster bootstrap: multiplicity per unit
        w = rng.multinomial(len(uc), np.full(len(uc), 1 / len(uc)))
        ww = w[inv[i]] * w[inv[j]]
        boots.append((hit * ww).sum() / max(ww.sum(), 1))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return est, lo, hi, len(i)


def main():
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    dur, nxt, unit = features()
    rng = np.random.default_rng(0)
    print(f"matched: |d dur| <= {DUR_TOL * 1000:.0f} ms and |d next-onset gap| <= {GAP_TOL * 1000:.0f} ms; chance 0.5")
    print(f"{'run':24s} {'set':9s} {'matched (95% CI)':>24s} {'pairs':>8s} {'unmatched':>9s}")
    for name, p in runs:
        z = dict(np.load(p, allow_pickle=True))
        for st in ("word", "sentence"):                      # saved widx are renumbered: map to index.npz rows
            z[f"val_{st}_widx"] = to_global(z[f"val_{st}_widx"], z[f"val_{st}_y"], z[f"val_{st}_corpus"])
        if name.startswith("CHECK"):                          # known answers on the same tokens
            for st in ("word", "sentence"):
                w, y = z[f"val_{st}_widx"], z[f"val_{st}_y"]
                if name == "CHECK_oracle":
                    z[f"val_{st}_logits"] = np.eye(50)[y]
                else:                                         # strong duration-only decoder: per-word Gaussian KDE
                    z[f"val_{st}_logits"] = duration_logits(w, dur, nxt)   # of (dur, next gap) on TRAIN words
        for st in ("word", "sentence"):
            keep = z[f"val_{st}_corpus"] != "Sherlock"
            w = z[f"val_{st}_widx"][keep]
            y = z[f"val_{st}_y"][keep]
            s = z[f"val_{st}_logits"][keep].astype(float)
            g = nxt[w]
            ok = ~np.isnan(g)
            s, y, w, g = s[ok], y[ok], w[ok], g[ok]
            m, lo, hi, npair = pair_score(s, y, dur[w], g, unit[w], True, rng)
            u = pair_score(s, y, dur[w], g, unit[w], False, rng, 0)[0] if st == "word" else float("nan")
            print(f"{name:24s} {st:9s} {m:8.3f} [{lo:.3f}, {hi:.3f}] {npair:8d} {u:9.3f}", flush=True)


if __name__ == "__main__":
    main()
