"""J + I + D + C combination on POOLED validation + test sentence rows (exports from analysis/export_preds.py).

J: joint ensemble (prior-corrected 50-way), I: isolated model (prior-corrected 50-way), D: gap-to-next-onset KDE
(0 for chunk-final words, as on the holdout), C: masked-LM context with neighbours sampled from the joint model's
top-20 (S samples), frequency-corrected. Weights by 2-fold CV over chunks (20 splits); reports the nested models
J, J+I, J+I+D, J+I+D+C on pooled rows and separately for the val and test splits.
Usage: python analysis/combo_pooled.py <joint.npz> <iso.npz> [S]
"""
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from lb.common import VOCAB50_NORM  # noqa: E402
from mlm_rescore import Ctx, lsm, sampled_ctx  # noqa: E402

GRID_I, GRID_D, GRID_B = (0, .25, .5, .75, 1.0), (0, .25, .5, 1.0), (0, .05, .1, .2, .3)


def acc10(s, y):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in np.unique(y)]))


def main():
    jz, iz = np.load(sys.argv[1]), np.load(sys.argv[2])
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    assert (jz["gidx"] == iz["gidx"]).all() and (jz["lens"] == iz["lens"]).all()
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    cnt = meta["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp50 = np.log(f / f.sum())
    full = jz["logp"].astype(np.float64)
    lens, v50, gi = jz["lens"], jz["v50"], jz["gidx"]
    J = lsm(full[:, :50] - lp50)
    I = lsm(iz["logp"].astype(np.float64)[:, :50] - lp50)
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    on, sess, zv, split = z["onset"].astype(float), z["sess"], z["v50"], z["split"]
    nxt = np.full(len(on), np.nan)
    same = sess[1:] == sess[:-1]
    nxt[:-1][same] = on[1:][same] - on[:-1][same]
    last = np.zeros(len(J), bool)
    last[np.cumsum(lens) - 1] = True
    gap = nxt[gi]
    have = ~last & ~np.isnan(gap)
    rng = np.random.default_rng(1)
    D = np.zeros_like(J)
    for c in range(50):
        tr = np.nonzero((zv == c) & (split == 0) & ~np.isnan(nxt) & (nxt < 3))[0]
        tr = rng.choice(tr, min(3000, len(tr)), replace=False)
        d2 = ((gap[have][:, None] - nxt[tr][None]) / 0.02) ** 2
        D[have, c] = np.log(np.exp(-0.5 * d2).mean(1) + 1e-12)
    D[have] = lsm(D[have])
    sc = v50 >= 0
    y = v50[sc]
    C = np.zeros_like(J)
    C[sc] = sampled_ctx(Ctx(), full, lens, meta["vocab"], sc, S, 20)
    C[sc] -= C[sc].mean(0)
    Js, Is, Ds, Cs = J[sc], I[sc], D[sc], C[sc]
    np.savez_compressed(os.path.join(os.path.dirname(sys.argv[1]), "combo_parts.npz"), J=Js, I=Is, D=Ds, C=Cs, y=y,
                        split=np.repeat(jz["split"], lens)[sc], grp=np.repeat(np.arange(len(lens)), lens)[sc])
    if os.environ.get("PARTS_ONLY"):
        return
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    sp = np.repeat(jz["split"], lens)[sc]
    print(f"rows {len(J)}, scored {sc.sum()} (val {int((sp == 1).sum())}, test {int((sp == 2).sum())}); alone: "
          f"J {acc10(Js, y):.3f}  I {acc10(Is, y):.3f}  D {acc10(Ds, y):.3f}  C {acc10(Cs, y):.3f}", flush=True)
    models = {"J": ((0,), (0,), (0,)), "J+I": (GRID_I, (0,), (0,)), "J+I+D": (GRID_I, GRID_D, (0,)),
              "J+I+D+C": (GRID_I, GRID_D, GRID_B)}
    rs = np.random.default_rng(0)
    splits = [rs.random(len(lens)) < 0.5 for _ in range(20)]
    res = {}
    for name, (gI, gD, gB) in models.items():
        cv, cvv, cvt, picks = [], [], [], []
        for h in splits:
            A = h[grp]
            for tr_, te_ in ((A, ~A), (~A, A)):
                best = max(itertools.product(gI, gD, gB),
                           key=lambda p: acc10(Js[tr_] + p[0] * Is[tr_] + p[1] * Ds[tr_] + p[2] * Cs[tr_], y[tr_]))
                s = Js + best[0] * Is + best[1] * Ds + best[2] * Cs
                cv.append(acc10(s[te_], y[te_]))
                cvv.append(acc10(s[te_ & (sp == 1)], y[te_ & (sp == 1)]))
                cvt.append(acc10(s[te_ & (sp == 2)], y[te_ & (sp == 2)]))
                picks.append(best)
        res[name] = np.array(cv)
        print(f"  {name:8s}: CV top-10 pooled {np.mean(cv):.3f} | val {np.mean(cvv):.3f} | test {np.mean(cvt):.3f}"
              f"   typical (wI, wD, beta) {max(set(picks), key=picks.count)}", flush=True)
    for a_, b_ in (("J+I", "J"), ("J+I+D", "J+I"), ("J+I+D+C", "J+I+D")):
        d = res[a_] - res[b_]
        print(f"  {a_} vs {b_}: {d.mean():+.3f} (sd over splits {d.std():.3f})")


if __name__ == "__main__":
    main()
