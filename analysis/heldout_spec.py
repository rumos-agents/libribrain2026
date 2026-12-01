"""Specialist weighting from many UNSEEN whole sessions, with the transfer slope measured directly and calibrated.

Data: server runs/export/<dir>/sess/*.npz fetched to analysis/cache/<dir>/sess (models scored on the frac75 held-out
sessions; OOS = indices of models that did NOT train on them) + their pooled val+test exports (analysis/cache/auto).
1. d'[m, c] per model and word (separation / own within-class SD), dev = d' - mean over models.
2. Transfer slope b: split the held-out SESSIONS into two disjoint random groups (R times); b = cov(dev_A, dev_B) /
   var(dev_A) pooled over (m, c); also b_freq / b_rare for the 25 most / least frequent words.
3. Calibration: predicted persistence (b at the size of the full held-out set, Spearman-Brown) vs measured slope of
   dev on val+test UNSEEN-session rows (Sherlock + TheMoth) regressed on dev on all held-out sessions.
4. Weights: d'_hat = mean + b_full * dev; diagonal w ~ d'_hat / sd, normalised; columns keep the equal-weight column's
   level and spread; scored macro top-10 on val+test (all rows and unseen-session rows) vs the equal-weight OOS pool.
Usage: python analysis/heldout_spec.py <dir> <oos indices comma> <val+test auto names comma, same order>
  e.g. python analysis/heldout_spec.py frac75_heldout 17,18 ph_frac75_s0,ph_frac75_s1
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

R = 40


def dprime(L, y):
    M = L.shape[0]
    D, SD = np.full((M, 50), np.nan), np.full((M, 50), np.nan)
    for c in range(50):
        p = y == c
        if p.sum() < 5:
            continue
        X1, X0 = L[:, p, c], L[:, ~p, c]
        sd = np.sqrt(0.5 * (X1.var(1) + X0.var(1)))
        D[:, c] = (X1.mean(1) - X0.mean(1)) / sd
        SD[:, c] = sd
    return D, SD


def dev(D):
    return D - np.nanmean(D, 0)


def slope(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return np.sum(a[m] * b[m]) / np.sum(a[m] ** 2)


def main():
    d, oos, names = sys.argv[1], [int(i) for i in sys.argv[2].split(",")], sys.argv[3].split(",")
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    fs = sorted(glob.glob(os.path.join(ROOT, f"analysis/cache/{d}/sess/*.npz")))
    parts = [np.load(x) for x in fs]
    H = [p["per"][oos].astype(np.float64) for p in parts]
    hy = [p["v50"] for p in parts]
    Ls = [np.array([lsm(h - lp)[yy >= 0] for h in Hs]) for Hs, yy in zip(H, hy)]
    ys = [yy[yy >= 0].astype(np.int64) for yy in hy]
    tks = []                                                         # sentence-text key per scored row
    for p in parts:
        st = np.r_[0, np.cumsum(p["lens"])[:-1]]
        k = np.repeat(np.array([hash(tuple(p["label"][a:a + l])) for a, l in zip(st, p["lens"])]), p["lens"])
        tks.append(k[p["v50"] >= 0])
    S = len(parts)
    cat = lambda idx: (np.concatenate([Ls[i] for i in idx], 1), np.concatenate([ys[i] for i in idx]))
    catk = lambda idx: np.concatenate([tks[i] for i in idx])
    Lh, yh = cat(range(S))
    print(f"{S} held-out sessions, {len(yh)} scored rows, {len(oos)} out-of-sample models")
    rng = np.random.default_rng(0)
    bs, bfq, brr = [], [], []
    order = np.argsort(-np.bincount(yh, minlength=50))
    freq, rare = order[:25], order[25:]
    for _ in range(R):
        g = rng.permutation(S)
        A, B = cat(g[: S // 2]), cat(g[S // 2:])
        nb = ~np.isin(catk(g[S // 2:]), catk(g[: S // 2]))          # halves disjoint in recordings AND texts
        dA, dB = dev(dprime(*A)[0]), dev(dprime(B[0][:, nb], B[1][nb])[0])
        bs.append(slope(dA, dB))
        bfq.append(slope(dA[:, freq], dB[:, freq]))
        brr.append(slope(dA[:, rare], dB[:, rare]))
    b_half = np.mean(bs)
    b_full = 2 * b_half / (1 + b_half)                                     # Spearman-Brown to all held-out sessions
    print(f"transfer slope between disjoint session halves b = {b_half:.3f} (sd {np.std(bs):.3f}); frequent words "
          f"{np.mean(bfq):.3f}, rare words {np.mean(brr):.3f}; for the full held-out set b_full = {b_full:.3f}")
    # val+test
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, task = z["v50"], z["lens"], z["task"]
    sc = v50 >= 0
    yv = v50[sc].astype(np.int64)
    unseen = np.isin(np.repeat(task, lens)[sc], ["Sherlock1", "TheMoth"])
    st = np.r_[0, np.cumsum(lens)[:-1]]
    vk = np.repeat(np.array([hash(tuple(z["label"][a:a + l])) for a, l in zip(st, lens)]), lens)[sc]
    unseen = unseen & ~np.isin(vk, np.concatenate(tks))                # text-disjoint from the held-out pool
    Lv = np.array([lsm(np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0].astype(np.float64) - lp)[sc]
                   for n in names])
    Dh, SDh = dprime(Lh, yh)
    Dv = dprime(Lv[:, unseen], yv[unseen])[0]
    meas = slope(dev(Dh), dev(Dv))
    print(f"CALIBRATION: predicted persistence {b_half:.3f}-{b_full:.3f}  vs measured slope held-out -> val+test "
          f"unseen-session rows {meas:.3f}")
    Dhat = np.nanmean(Dh, 0) + b_full * dev(Dh)
    ok = np.isfinite(Dhat).all(0)
    M = len(oos)
    W = np.full((M, 50), 1.0 / M)
    for c in np.nonzero(ok)[0]:
        w = np.maximum(Dhat[:, c], 0) / SDh[:, c]
        if w.sum() > 0:
            W[:, c] = w / w.sum()
    mu, Eh = Lh.mean(1), Lh.mean(0)
    CA = np.einsum("mc,mnc->nc", W, Lh - mu[:, None, :])
    for tag, m in (("all val+test", np.ones(len(yv), bool)), ("unseen-session rows", unseen)):
        Sv = np.einsum("mc,mnc->nc", W, Lv[:, m] - mu[:, None, :]) / CA.std(0) * Eh.std(0) + Eh.mean(0)
        E = Lv[:, m].mean(0)
        print(f"{tag:20s}: equal OOS pool {macro(E, yv[m]):.4f}; specialist-weighted {macro(Sv, yv[m]):.4f} "
              f"({macro(Sv, yv[m]) - macro(E, yv[m]):+.4f}); weight range {W[:, ok].min():.2f}..{W[:, ok].max():.2f}")


if __name__ == "__main__":
    main()
