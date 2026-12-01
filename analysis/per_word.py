"""Per-word analysis from val_preds_*.npz: recall@10 / @1 per competition word (vs its train frequency),
per corpus, and the most common top-1 confusions. Usage: python analysis/per_word.py <val_preds.npz> [set]
set: val_sentstart (default) | val_sentence | val_word"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50, VOCAB50_NORM  # noqa: E402


def main():
    z = np.load(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "val_sentstart"
    lg, y, corp = z[f"{name}_logits"].astype(np.float32), z[f"{name}_y"].astype(int), z[f"{name}_corpus"]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    freq = np.array([cnt[w] for w in VOCAB50_NORM], dtype=float)
    top = np.argsort(-lg, 1)
    hit10 = (top[:, :10] == y[:, None]).any(1)
    hit1 = top[:, 0] == y
    print(f"{name} (step {int(z['step'])}): n={len(y)}, classes={len(np.unique(y))}, "
          f"BAcc@10={np.mean([hit10[y == c].mean() for c in np.unique(y)]):.3f}, "
          f"BAcc@1={np.mean([hit1[y == c].mean() for c in np.unique(y)]):.3f}")
    rows = []
    for c in np.unique(y):
        m = y == c
        rows.append((VOCAB50[c], int(m.sum()), int(freq[c]), hit10[m].mean(), hit1[m].mean()))
    rows.sort(key=lambda r: -r[3])
    print(f"\n {'word':10s} {'n_val':>6s} {'n_train':>8s}  recall@10  recall@1")
    for r in rows:
        print(f" {r[0]:10s} {r[1]:6d} {r[2]:8d}    {r[3]:.2f}      {r[4]:.2f}")
    r10 = np.array([r[3] for r in rows])
    lf = np.log([r[2] for r in rows])
    print(f"\n corr(log train freq, recall@10) = {np.corrcoef(lf, r10)[0, 1]:+.2f}  (strongly + => frequency bias)")
    # how often each word appears in the top-10 at all (prior leakage into ranking)
    in_top = np.bincount(top[:, :10].ravel(), minlength=50) / len(y)
    o = np.argsort(-in_top)
    print(" most often in top-10:", ", ".join(f"{VOCAB50[i]} {in_top[i]:.2f}" for i in o[:8]),
          "| least:", ", ".join(f"{VOCAB50[i]} {in_top[i]:.2f}" for i in o[-5:]))
    for c in sorted(set(corp)):
        m = corp == c
        if m.sum() >= 50:
            cl = np.unique(y[m])
            print(f" corpus {c:11s} n={m.sum():5d} BAcc@10={np.mean([hit10[m][y[m] == k].mean() for k in cl]):.3f}")
    conf = Counter((VOCAB50[a], VOCAB50[b]) for a, b in zip(y, top[:, 0]) if a != b)
    print(" top-1 confusions (true -> predicted):", ", ".join(f"{a}->{b} {n}" for (a, b), n in conf.most_common(10)))


if __name__ == "__main__":
    main()
