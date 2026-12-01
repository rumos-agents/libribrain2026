"""Significance-gated specialist weighting: only model x word specialisations far above noise may move the weights.

On the fitting split A: I[m, c] = AUC advantage over the mean model; SE[m, c] from REPS chunk bootstraps; z = I / SE.
Variants (everything else stays at equal weight), scored macro top-10 on the other split vs the equal-weight pool and
vs the submitted 6:
  boost : weight x2 where z > Z, x0.5 where z < -Z, renormalised per word
  soft  : I_s = sign(I) * max(|I| - Z*SE, 0) (soft threshold), weights softmax(k * I_s), k in KS
  mlgate: class-balanced ML stacking (simplex per word, as stack_ml.py) with theta free ONLY for |z| > Z
Usage: python analysis/spec_gated.py [pool=all|6]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, aucs, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

ZS = (2.0, 3.0, 4.0)
KS = (50.0, 100.0)
REPS = 100


def adv(L, y):
    A = np.array([aucs(Lm, y) for Lm in L])
    return np.nan_to_num(A - np.nanmean(A, 0))


def comb(W, L):
    return np.einsum("mc,mnc->nc", W, L)


def mlgate(L, y, mask, lam=1e-3, steps=200):
    M = L.shape[0]
    X, Y = torch.tensor(L), torch.tensor(y)
    mk = torch.tensor(mask, dtype=torch.float64)
    cw = torch.tensor(1.0 / np.maximum(np.bincount(y, minlength=50), 1))
    th = torch.zeros((M, 50), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        W = torch.softmax(th * mk, 0)
        loss = torch.nn.functional.cross_entropy((W[:, None, :] * X).sum(0), Y, weight=cw) + lam * ((th * mk) ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return torch.softmax(th * mk, 0).detach().numpy()


def main():
    pool = sys.argv[1] if len(sys.argv) > 1 else "all"
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    a = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13_per50.npz"))["per"].astype(np.float64)
    b = np.load(os.path.join(ROOT, "analysis/cache/valtest_emb_ctrl_per50.npz"))["per"].astype(np.float64)
    z = np.load(os.path.join(ROOT, "analysis/cache/valtest_all13.npz"))
    v50, lens, split = z["v50"], z["lens"], z["split"]
    sc = v50 >= 0
    y = v50[sc].astype(np.int64)
    L = np.array([lsm(p - lp)[sc] for p in list(a) + list(b)])
    E6 = L[:6].mean(0)
    if pool == "6":
        L = L[:6]
    M = L.shape[0]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    sp = split[grp]
    rng = np.random.default_rng(0)
    for tag, s in (("val->test", 1), ("test->val", 2)):
        A, B = sp == s, sp != s
        LA, yA, gA = L[:, A], y[A], grp[A]
        I = adv(LA, yA)
        ch = np.unique(gA)
        rows_of = {c: np.nonzero(gA == c)[0] for c in ch}
        boots = []
        for _ in range(REPS):
            bi = np.concatenate([rows_of[c] for c in rng.choice(ch, len(ch))])
            boots.append(adv(LA[:, bi], yA[bi]))
        SE = np.std(boots, 0) + 1e-9
        Z = I / SE
        ref, eqp = macro(E6[B], y[B]), macro(L[:, B].mean(0), y[B])
        print(f"{tag}: submitted-6 {ref:.4f}; equal pool({M}) {eqp - ref:+.4f}  |  |z| quantiles 50/90/99%: "
              f"{np.percentile(np.abs(Z), [50, 90, 99]).round(2)}")
        LB_ = L[:, B]
        for zt in ZS:
            pos, neg = Z > zt, Z < -zt
            n_exp = 850 * M / 17 * 2 * (1 - __import__("math").erf(zt / np.sqrt(2))) / 2
            Wb = np.where(pos, 2.0, np.where(neg, 0.5, 1.0))
            Wb /= Wb.sum(0)
            Is = np.sign(I) * np.maximum(np.abs(I) - zt * SE, 0)
            line = (f"  Z={zt:.0f}: {int(pos.sum())} pos / {int(neg.sum())} neg significant (chance ~{n_exp:.1f});"
                    f" boost {macro(comb(Wb, LB_), y[B]) - ref:+.4f}")
            for k in KS:
                Ws = np.exp(k * (Is - Is.max(0)))
                Ws /= Ws.sum(0)
                line += f"; soft k{k:.0f} {macro(comb(Ws, LB_), y[B]) - ref:+.4f}"
            Wm = mlgate(LA, yA, (pos | neg).astype(float))
            line += f"; mlgate {macro(comb(Wm, LB_), y[B]) - ref:+.4f}"
            print(line)


if __name__ == "__main__":
    main()
