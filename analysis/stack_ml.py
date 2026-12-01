"""Principled per-word ensemble weights: regularised maximum-likelihood stacking (convex).

score_c(x) = sum_m W[m, c] * L_m(x)_c   (L_m = prior-corrected 50-way log-softmax of model m), p = softmax_c(score)
W = softmax over models of theta (per word: non-negative, sums to 1 -> pure weighting, no rescaling);
theta minimises CLASS-BALANCED NLL (matches the balanced metric) + lam * sum theta^2 (shrinks to equal)
variants: 'perword' (W[m, c], M*50 params), 'global' (W[m], M params). lam chosen by 2-fold CV over chunks INSIDE the
fitting split; then refit on the whole fitting split and score macro top-10 on the other split (val->test, test->val)
vs the submitted 6 (equal weights) and vs the equal-weight pool.
Usage: python analysis/stack_ml.py [pool=all|6]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_word_luck import ROOT, lsm, macro  # noqa: E402

sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402

LAMS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def fit(L, y, lam, perword, steps=300):
    M = L.shape[0]
    X = torch.tensor(L, dtype=torch.float64)                         # [M, n, 50]
    Y = torch.tensor(y)
    th = torch.zeros((M, 50) if perword else (M, 1), dtype=torch.float64, requires_grad=True)
    cw = torch.tensor(1.0 / np.maximum(np.bincount(y, minlength=50), 1), dtype=torch.float64)   # class-balanced
    opt = torch.optim.LBFGS([th], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        W = torch.softmax(th, 0)                                     # simplex per word: pure weighting
        S = (W[:, None, :] * X).sum(0)
        loss = torch.nn.functional.cross_entropy(S, Y, weight=cw) + lam * (th ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return torch.softmax(th, 0).detach().numpy()


def apply(W, L):
    return (W[:, None, :] * L).sum(0)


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
    if pool == "6":
        L = L[:6]
    grp = np.repeat(np.arange(len(lens)), lens)[sc]
    sp = split[grp]
    rng = np.random.default_rng(0)
    E6 = L[:6].mean(0) if pool == "all" else L.mean(0)
    for tag, A in (("val->test", sp == 1), ("test->val", sp == 2)):
        B = ~A
        ref, eqp = macro(E6[B], y[B]), macro(L[:, B].mean(0), y[B])
        print(f"{tag}: submitted-6 {ref:.4f}; equal-weight pool({L.shape[0]}) {eqp - ref:+.4f}")
        for perword in (False, True):
            cv = {}
            ga = grp[A]
            h = rng.random(len(lens)) < 0.5
            for lam in LAMS:
                s = []
                for fold in (h, ~h):
                    tr, te = fold[ga], ~fold[ga]
                    W = fit(L[:, A][:, tr], y[A][tr], lam, perword)
                    Xt = torch.tensor(apply(W, L[:, A][:, te]))
                    yt = y[A][te]
                    cwt = torch.tensor(1.0 / np.maximum(np.bincount(yt, minlength=50), 1))
                    s.append(float(torch.nn.functional.cross_entropy(Xt, torch.tensor(yt), weight=cwt)))
                cv[lam] = np.mean(s)
            lam = min(cv, key=cv.get)
            W = fit(L[:, A], y[A], lam, perword)
            g = macro(apply(W, L[:, B]), y[B]) - ref
            nll_eq = float(torch.nn.functional.cross_entropy(torch.tensor(L[:, B].mean(0)), torch.tensor(y[B])))
            nll = float(torch.nn.functional.cross_entropy(torch.tensor(apply(W, L[:, B])), torch.tensor(y[B])))
            print(f"  {'per-word' if perword else 'global  '} lam*={lam:g} (CV NLL {cv[lam]:.4f}): top-10 {g:+.4f}; "
                  f"held-out NLL {nll:.4f} vs equal pool {nll_eq:.4f}; W range {W.min():.3f}..{W.max():.3f}, sum/word "
                  f"{W.sum(0).mean():.2f}")


if __name__ == "__main__":
    main()
