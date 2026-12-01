"""How different are the joint ensemble (J) and the LM context (C) predictions? (parts from combo_pooled.py)
Top-10 overlap, per-row hit agreement, rows where only one of them has the true word in its top-10, hit
correlation, and macro top-10 of each alone and of the oracle "either hits". Usage: python analysis/lm_diff.py parts.npz
"""
import sys

import numpy as np


def hits(s, y):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return rank <= 10


def macro(h, y):
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def main():
    z = np.load(sys.argv[1])
    J, C, I, y = z["J"], z["C"], z["I"], z["y"]
    for name, X in (("C (LM context)", C), ("I (isolated MEG)", I)):
        hj, hx = hits(J, y), hits(X, y)
        tj, tx = np.argsort(-J, 1)[:, :10], np.argsort(-X, 1)[:, :10]
        ov = np.mean([len(set(a) & set(b)) for a, b in zip(tj, tx)])
        print(f"J vs {name}: top-10 overlap {ov:.2f}/10 | macro top-10 J {macro(hj, y):.3f}, {name.split()[0]} {macro(hx, y):.3f}, "
              f"either (oracle) {macro(hj | hx, y):.3f}")
        print(f"   rows: both hit {np.mean(hj & hx):.3f}, only J {np.mean(hj & ~hx):.3f}, only {name.split()[0]} "
              f"{np.mean(~hj & hx):.3f}, neither {np.mean(~hj & ~hx):.3f}; hit correlation {np.corrcoef(hj, hx)[0, 1]:.2f}")
        rj = (J > J[np.arange(len(y)), y][:, None]).sum(1)
        rx = (X > X[np.arange(len(y)), y][:, None]).sum(1)
        print(f"   rank of true word: Spearman-like correlation {np.corrcoef(np.argsort(np.argsort(rj)), np.argsort(np.argsort(rx)))[0, 1]:.2f}")


if __name__ == "__main__":
    main()
