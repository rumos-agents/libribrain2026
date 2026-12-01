"""Validate heldout_spec.py's transfer-slope estimator on the data we have.

Pool = one split (val or test) of the pooled exports, 17 models, grouped by RECORDING (session). Predicted persistence
= slope between disjoint session halves of the pool (Spearman-Brown to the full pool). Measured = slope of the other
split's specialisation on the pool's (regression through the origin over model x word). Both on all rows and with
only unseen-session corpora (Sherlock + TheMoth; TIMIT/MOCHA are zones of training sessions). Then the weighting
(diagonal d', shrunk by the predicted slope) scored on the other split vs the equal-weight pool.
Usage: python analysis/validate_slope.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heldout_spec import dev, dprime, slope  # noqa: E402
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

R = 40


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split, gidx, task = z["v50"], z["lens"], z["split"], z["gidx"], z["task"]
    sc = v50 >= 0
    y = v50[sc].astype(np.int64)
    sess = np.load(os.path.join(ROOT, "data/index/index.npz"))["sess"][gidx][sc]
    sp = np.repeat(split, lens)[sc]
    tk = np.repeat(task, lens)[sc]
    L = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    M = L.shape[0]
    lab = z["label"]
    st = np.r_[0, np.cumsum(lens)[:-1]]
    tkey = np.repeat(np.array([hash(tuple(lab[s0:s0 + l])) for s0, l in zip(st, lens)]), lens)[sc]   # sentence text
    rng = np.random.default_rng(0)
    for subset, keep in (("all corpora", np.ones(len(y), bool)), ("unseen-session corpora", np.isin(tk, ["Sherlock1", "TheMoth"]))):
        for tag, s in (("val->test", 1), ("test->val", 2)):
            P, O = (sp == s) & keep, (sp != s) & keep
            us = np.unique(sess[P])
            # rows per session: halves balanced by random assignment
            bs = []
            for _ in range(R):
                g = rng.permutation(us)
                hA = np.isin(sess, g[: len(us) // 2]) & P
                hB = np.isin(sess, g[len(us) // 2:]) & P & ~np.isin(tkey, tkey[hA])    # text-disjoint too
                dA, dB = dev(dprime(L[:, hA], y[hA])[0]), dev(dprime(L[:, hB], y[hB])[0])
                bs.append(slope(dA, dB))
            bh = np.mean(bs)
            bf = 2 * bh / (1 + bh)
            Dp, SDp = dprime(L[:, P], y[P])
            O = O & ~np.isin(tkey, tkey[P])                                          # target text-disjoint
            Do = dprime(L[:, O], y[O])[0]
            meas = slope(dev(Dp), dev(Do))
            Dhat = np.nanmean(Dp, 0) + bf * dev(Dp)
            ok = np.isfinite(Dhat).all(0)
            W = np.full((M, 50), 1.0 / M)
            for c in np.nonzero(ok)[0]:
                w = np.maximum(Dhat[:, c], 0) / SDp[:, c]
                if w.sum() > 0:
                    W[:, c] = w / w.sum()
            mu, Ep = L[:, P].mean(1), L[:, P].mean(0)
            CA = np.einsum("mc,mnc->nc", W, L[:, P] - mu[:, None, :])
            Sv = np.einsum("mc,mnc->nc", W, L[:, O] - mu[:, None, :]) / CA.std(0) * Ep.std(0) + Ep.mean(0)
            E = L[:, O].mean(0)
            print(f"{subset:22s} {tag}: {len(us):2d} recordings in pool; predicted persistence {bh:.3f} (half) / "
                  f"{bf:.3f} (full pool); MEASURED {meas:.3f} | weighting vs equal-17: {macro(Sv, y[O]) - macro(E, y[O]):+.4f}")


if __name__ == "__main__":
    main()
