"""BAcc@10 for tau in {0, 0.5, 1} (logits - tau * log train prior) from val_preds npz files.
Usage: python analysis/tau_table.py <npz> [<npz> ...]"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], dtype=float) + 1
    lp = np.log(f / f.sum())
    print(f"{'file':60s} {'set':14s}  tau0   tau.5  tau1")
    for p in sys.argv[1:]:
        z = np.load(p)
        for name in ("val_sentstart", "val_sentence", "val_word"):
            if f"{name}_logits" not in z.files:
                continue
            lg, y = z[f"{name}_logits"].astype(np.float32), z[f"{name}_y"].astype(int)
            r = [bacc_at_k(lg - t * lp, y, 10)[0] for t in (0.0, 0.5, 1.0)]
            print(f"{p[-60:]:60s} {name:14s} {r[0]:.3f}  {r[1]:.3f}  {r[2]:.3f}")


if __name__ == "__main__":
    main()
