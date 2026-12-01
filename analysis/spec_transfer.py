"""Is per-seed word specialisation real ACROSS sessions, or only within a session? Noise-corrected.

I[m, c] = model m's per-word AUC minus the mean over models (17 models, pooled val+test exports).
r_vt = corr(I_val, I_test) over model x word pairs. Reliability of each side = split-half r within that split (random
chunk halves), Spearman-Brown corrected to the full split. Disattenuated r = r_vt / sqrt(rel_val * rel_test) estimates
the correlation of the TRUE val and test specialisations (1 = same specialists across sessions). Also: the in-sample
(oracle) gain of per-word weighting on test with weights fitted on test itself = upper bound of what perfectly
estimated specialisation could give; and the predicted r_vt if each side had f x more rows.
Usage: python analysis/spec_transfer.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import MIN_N, ROOT, aucs, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402


def adv(L, y, idx):
    A = np.array([aucs(Lm[idx], y[idx]) for Lm in L])
    return A - np.nanmean(A, 0)


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split = z["v50"], z["lens"], z["split"]
    sc = v50 >= 0
    y = v50[sc]
    L = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    sp = split[grp]
    ok = np.array([((y[sp == 1] == c).sum() >= 2 * MIN_N) and ((y[sp == 2] == c).sum() >= 2 * MIN_N) for c in range(50)])
    Iv, It = adv(L, y, sp == 1), adv(L, y, sp == 2)
    r_vt = np.corrcoef(Iv[:, ok].ravel(), It[:, ok].ravel())[0, 1]
    rng = np.random.default_rng(0)
    rel = {}
    for s in (1, 2):
        rs = []
        for _ in range(10):
            h = rng.random(len(lens)) < 0.5
            A, B = (sp == s) & h[grp], (sp == s) & ~h[grp]
            rs.append(np.corrcoef(adv(L, y, A)[:, ok].ravel(), adv(L, y, B)[:, ok].ravel())[0, 1])
        r = np.mean(rs)
        rel[s] = 2 * r / (1 + r)
        print(f"split {s}: split-half r {r:+.3f} -> reliability of the full split {rel[s]:.3f}")
    true_r = r_vt / np.sqrt(rel[1] * rel[2])
    print(f"val vs test specialisation r = {r_vt:+.3f}; disattenuated (true val vs true test) = {true_r:+.3f}")
    for fx in (2, 4, 10):
        rv = fx * rel[1] / (1 + (fx - 1) * rel[1])
        rt = fx * rel[2] / (1 + (fx - 1) * rel[2])
        print(f"  with {fx:>2d}x more held-out rows per side: expected r_vt {true_r * np.sqrt(rv * rt):+.3f}")
    E = L[:6].mean(0)
    te = sp == 2
    for k in (50.0, 100.0):
        w = np.exp(k * (It - np.nanmax(It, 0)))
        w = np.nan_to_num(w / np.nansum(w, 0))
        S = np.einsum("mc,mnc->nc", w, L[:, te] - L[:, te].mean(1, keepdims=True)) + E[te].mean(0)
        S = np.where(ok[None], S, E[te])
        print(f"ORACLE (weights fitted on test, scored on test) k={k:.0f}: {macro(S, y[te]) - macro(E[te], y[te]):+.4f}")


if __name__ == "__main__":
    main()
