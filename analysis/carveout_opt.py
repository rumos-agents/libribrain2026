"""Optimal held-out ('carve-out') fraction f: data cost vs per-seed specialisation gain.

Inputs (fetched from the server):
  analysis/cache/frac75_heldout/sess/*.npz : 21 models on the 28 held-out Sherlock sessions (order configs/ckpts21.json:
      0-16 = the 17 refs, 17/18 = ph_frac75_s0/s1 (did NOT train on these sessions), 19/20 = ph_base_s0/s1)
  analysis/cache/auto/{ph_frac75_s0,ph_frac75_s1,ph_base_s0,ph_base_s1}_per50.npz : pooled val+test
COST: D = mean pooled macro top-10 of the frac75 pair minus the ph_base pair (singles and pair-ensembles), at
  F75 = 0.204 of training words held out; C(f) = D * log(1-f)/log(1-F75) (log-data scaling).
GAIN (measured on the out-of-sample pair, then scaled): per-word level-free softmax weights between the two frac75
  models, fitted on n(f) = f * 305,294 held-out-style rows (subsampled by chunk from the 63k held-out rows; f > F75
  not measurable), scored on pooled val+test vs their equal-weight pair. Scale to an M-member ensemble by R =
  oracle gain (fitted and scored on test) of the 17 refs / oracle gain of the frac75 pair.
NET(f) = R * G2(f) + C(f) (C is negative when less data hurts). Also: transfer r of the pair's specialisation
  held-out -> val+test, raw and noise-corrected.
Usage: python analysis/carveout_opt.py [--selftest]  (selftest: m00/m01 in-sample Kaggle export instead of frac75)
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, aucs, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

F75, N_TRAIN = float(os.environ.get("F75", "0.225")), 305294
FS = (0.025, 0.05, 0.10, 0.15, 0.225)
KS = (20.0, 50.0, 100.0)
REPS = 20
F_CAP, MIN_NET = 0.15, 0.005


def load_lp():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    return np.log(f / f.sum())


def weighted(Lpair, I, k, ok, E):
    w = np.exp(k * (I - I.max(0)))
    w /= w.sum(0)
    S = np.einsum("mc,mnc->nc", w, Lpair - Lpair.mean(1, keepdims=True)) + E.mean(0)
    return np.where(ok[None], S, E)


def main():
    selftest = "--selftest" in sys.argv
    lp = load_lp()
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split = z["v50"], z["lens"], z["split"]
    sc = v50 >= 0
    yv = v50[sc]
    grp_v = np.repeat(np.arange(len(lens)), lens)[sc]
    te = split[grp_v] == 2
    # held-out rows
    if selftest:
        t = np.load(os.path.join(ROOT, "analysis/cache/train_per50.npz"))
        H = t["per"][[0, 1]].astype(np.float64)
        hv, hl = t["v50"], t["lens"]
        pv = lambda n: np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"][n]
        pair_v = [pv(0), pv(1)]
        ctrl_v = [pv(2), pv(3)]
    else:
        fs = sorted(glob.glob(os.path.join(ROOT, "analysis/cache/frac75_heldout/sess/*.npz")))
        parts = [np.load(f) for f in fs]
        H = np.concatenate([p["per"][[17, 18]] for p in parts], 1).astype(np.float64)
        hv = np.concatenate([p["v50"] for p in parts])
        hl = np.concatenate([p["lens"] for p in parts])
        ld = lambda n: np.load(os.path.join(ROOT, f"analysis/cache/auto/{n}_per50.npz"))["per"][0]
        pair_v = [ld("ph_frac75_s0"), ld("ph_frac75_s1")]
        ctrl_v = [ld("ph_base_s0"), ld("ph_base_s1")]
    hs = hv >= 0
    yh = hv[hs]
    Lh = np.array([lsm(p - lp)[hs] for p in H])
    grp_h = np.repeat(np.arange(len(hl)), hl)[hs]
    Lp = np.array([lsm(p.astype(np.float64) - lp)[sc] for p in pair_v])
    Lc = np.array([lsm(p.astype(np.float64) - lp)[sc] for p in ctrl_v])
    # COST
    sp = [macro(L, yv) for L in Lp]
    scs = [macro(L, yv) for L in Lc]
    Ep, Ec = Lp.mean(0), Lc.mean(0)
    D1, D2 = np.mean(sp) - np.mean(scs), macro(Ep, yv) - macro(Ec, yv)
    print(f"held-out rows {len(yh)} ({len(hl)} chunks); val+test rows {len(yv)}")
    print(f"COST: singles reduced-data {np.round(sp, 4)} vs full {np.round(scs, 4)} -> D = {D1:+.4f}; "
          f"pair-ensembles {macro(Ep, yv):.4f} vs {macro(Ec, yv):.4f} -> {D2:+.4f}  (at f = {F75})")
    D = D2
    # transfer of the pair's specialisation
    ok = np.array([(yh == c).sum() >= 30 and (yv == c).sum() >= 30 for c in range(50)])
    Ah = np.array([aucs(L, yh) for L in Lh])
    Av = np.array([aucs(L, yv) for L in Lp])
    dh, dv = (Ah[0] - Ah[1])[ok], (Av[0] - Av[1])[ok]
    r = np.corrcoef(dh, dv)[0, 1]
    rng = np.random.default_rng(0)

    def split_rel(L, y, g, nch):
        rs = []
        for _ in range(10):
            h = rng.random(nch) < 0.5
            A, B = h[g], ~h[g]
            a = np.array([aucs(Lm[A], y[A]) for Lm in L])
            b = np.array([aucs(Lm[B], y[B]) for Lm in L])
            rs.append(np.corrcoef((a[0] - a[1])[ok], (b[0] - b[1])[ok])[0, 1])
        rr = np.mean(rs)
        return 2 * rr / (1 + rr)

    relh, relv = split_rel(Lh, yh, grp_h, len(hl)), split_rel(Lp, yv, grp_v, len(lens))
    print(f"pair specialisation: held-out reliability {relh:.3f}, val+test reliability {relv:.3f}, "
          f"held-out -> val+test r {r:+.3f}, noise-corrected {r / np.sqrt(max(relh, 1e-3) * max(relv, 1e-3)):+.3f}")
    # GAIN curve for the pair
    ref = macro(Ep, yv)
    chunks = np.unique(grp_h)
    rows_of = np.split(np.argsort(grp_h, kind="stable"), np.cumsum(np.bincount(grp_h, minlength=len(hl)))[:-1])
    G2, cs = {}, {}
    for f in FS:
        n = int(f * N_TRAIN)
        for k in KS:
            gs = []
            for _ in range(REPS if n < len(yh) else 1):
                perm = rng.permutation(chunks)
                idx = np.concatenate([rows_of[c] for c in perm])[:n]
                okk = ok & np.array([(yh[idx] == c).sum() >= 5 for c in range(50)])
                I = np.array([aucs(L[idx], yh[idx]) for L in Lh])
                I = np.nan_to_num(I - np.nanmean(I, 0))
                gs.append(macro(weighted(Lp, I, k, okk, Ep), yv) - ref)
                if k == KS[0]:
                    hv_ = rng.random(len(lens)) < 0.5
                    B = hv_[grp_v]
                    av = np.array([aucs(L[B], yv[B]) for L in Lp])
                    cs.setdefault(f, []).append(np.corrcoef((I[0] - I[1])[ok], (av[0] - av[1])[ok])[0, 1])
            G2[(f, k)] = (np.mean(gs), np.std(gs))
    # gain vs estimate quality for the 17-model pool: halves A/B of val+test; estimate = lam * I_A + noise
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    L17 = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    E6 = L17[:6].mean(0)
    pts = []
    for _ in range(8):
        h = rng.random(len(lens)) < 0.5
        A, B = h[grp_v], ~h[grp_v]
        okb = np.array([(yv[A] == c).sum() >= 15 and (yv[B] == c).sum() >= 15 for c in range(50)])
        IA = np.array([aucs(L[A], yv[A]) for L in L17]); IA = np.nan_to_num(IA - np.nanmean(IA, 0))
        IB = np.array([aucs(L[B], yv[B]) for L in L17]); IB = np.nan_to_num(IB - np.nanmean(IB, 0))
        sd = IA[:, okb].std()
        refB = macro(E6[B], yv[B])
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            Ih = lam * IA + np.sqrt(1 - lam ** 2) * rng.normal(0, sd, IA.shape)
            c = np.corrcoef(Ih[:, okb].ravel(), IB[:, okb].ravel())[0, 1]
            for k in KS:
                pts.append((c, k, macro(weighted(L17[:, B], Ih, k, okb, E6[B]), yv[B]) - refB))
    pts = np.array(pts)
    curve = {}
    for k in KS:
        q = pts[pts[:, 1] == k]
        curve[k] = np.polyfit(q[:, 0], q[:, 2], 1)            # gain ~ a*c + b over the observed c range
        print(f"17-model gain vs estimate quality c (k{k:.0f}): gain = {curve[k][0]:+.4f}*c {curve[k][1]:+.4f}; "
              f"c observed up to {q[:, 0].max():.2f}")
    print(f"{'f':>6s} {'rows':>7s} {'c(f)':>6s} {'cost C(f)':>10s} " + " ".join(f"{'G17 k' + str(int(k)):>9s}" for k in KS)
          + "   NET best | pair-measured G2 (k20/k50/k100)")
    rows = []
    for f in FS:
        C = D * np.log(1 - f) / np.log(1 - F75)
        c = float(np.nanmean(cs[f]))
        cmax = pts[:, 0].max()
        g17 = {k: np.polyval(curve[k], min(c, cmax)) for k in KS}   # no extrapolation beyond observed c
        kb = max(KS, key=lambda k: g17[k])
        net = g17[kb] + C
        print(f"{f:6.3f} {int(f * N_TRAIN):7d} {c:6.3f} {C:+10.4f} " + " ".join(f"{g17[k]:+9.4f}" for k in KS)
              + f"   {net:+.4f} (k{kb:.0f}) | " + "/".join(f"{G2[(f, k)][0]:+.4f}" for k in KS))
        rows.append((f, net))
    # CONSERVATIVE decision (user + agent): f capped at F_CAP; require net >= MIN_NET; take the SMALLEST f whose net
    # is within 80% of the best allowed net (the cost is certain for every row, the gain is fragile)
    allowed = [(f, n) for f, n in rows if f <= F_CAP + 1e-9]
    bestn = max(n for _, n in allowed)
    if bestn < MIN_NET:
        print(f"DECISION: f = 0 (best allowed net {bestn:+.4f} < {MIN_NET})")
    else:
        f = min(f for f, n in allowed if n >= 0.8 * bestn)
        print(f"DECISION: f = {f} (net {dict(allowed)[f]:+.4f}; best allowed {bestn:+.4f}; cap {F_CAP})")


if __name__ == "__main__":
    main()
