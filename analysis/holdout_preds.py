"""Distribution of predictions on the holdout (from a submission CSV): how many distinct words appear
as top-1, how often each word is in the top-10, per source (868 sentence rows, then 92 isolated rows).
Under a balanced metric a healthy model spreads its top-10 over many words.
Usage: python analysis/holdout_preds.py <submission.csv> [...]"""
import sys

import numpy as np
import pandas as pd

N_SENT = 868


def main():
    for p in sys.argv[1:]:
        df = pd.read_csv(p)
        words = [c for c in df.columns[1:51]]
        P = df[words].to_numpy()
        print(f"\n== {p}")
        for name, sl in (("sentence", slice(0, N_SENT)), ("isolated", slice(N_SENT, None))):
            x = P[sl]
            top1 = x.argmax(1)
            top10 = np.argsort(-x, 1)[:, :10]
            c1 = np.bincount(top1, minlength=50) / len(x)
            c10 = np.bincount(top10.ravel(), minlength=50) / len(x)
            ent = -(x * np.log(x + 1e-12)).sum(1).mean()
            o = np.argsort(-c10)
            print(f" {name:8s} rows {len(x):4d}: distinct top-1 words {int((c1 > 0).sum()):2d}, mean entropy {ent:.2f} "
                  f"(uniform {np.log(50):.2f}); words never in any top-10: {int((c10 == 0).sum())}")
            print(f"   most in top-10: " + ", ".join(f"{words[i]} {c10[i]:.2f}" for i in o[:8]))
            print(f"   top-1 share of most common word: {words[int(c1.argmax())]} {c1.max():.2f}")


if __name__ == "__main__":
    main()
