"""Per checkpoint (val_preds_steps/*.npz): isolated-word top-10, sentence-start top-10 and the duration-matched pair
score on isolated words, overall and by word-duration thirds. Sherlock rows dropped (same tokens for all runs).
Usage: python analysis/pair_by_length.py <run_dir> [...]
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402
from pair_identity import features, pair_score  # noqa: E402
from widx_global import to_global  # noqa: E402


def main():
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    dur, nxt, unit = features()
    rng = np.random.default_rng(0)
    for run in sys.argv[1:]:
        files = sorted(glob.glob(os.path.join(run, "val_preds_steps", "*.npz")))
        z0 = np.load(files[0], allow_pickle=True)
        g_all = to_global(z0["val_word_widx"], z0["val_word_y"], z0["val_word_corpus"])
        k = z0["val_word_corpus"] != "Sherlock"
        g = g_all[k]
        ok = ~np.isnan(nxt[g])
        g = g[ok]
        q1, q2 = np.quantile(dur[g], [1 / 3, 2 / 3])
        print(f"{run}  (duration thirds: <= {q1 * 1000:.0f} ms, <= {q2 * 1000:.0f} ms, longer)")
        print(f"{'step':>6} {'iso top10':>9} {'sentstart top10':>15} | pair: {'all':>5} {'short':>6} {'mid':>6} {'long':>6}")
        for p in files:
            z = np.load(p, allow_pickle=True)
            assert (z["val_word_widx"] == z0["val_word_widx"]).all()
            y = z["val_word_y"][k][ok]
            s = z["val_word_logits"][k][ok].astype(float)
            ks = z["val_sentstart_corpus"] != "Sherlock"
            ss = bacc_at_k(z["val_sentstart_logits"][ks].astype(float) - lp, z["val_sentstart_y"][ks], 10)[0]
            cells = []
            for m in (np.ones(len(g), bool), dur[g] <= q1, (dur[g] > q1) & (dur[g] <= q2), dur[g] > q2):
                cells.append(pair_score(s[m], y[m], dur[g][m], nxt[g][m], unit[g][m], True, rng, 0)[0])
            print(f"{int(z['step']):6d} {bacc_at_k(s - lp, y, 10)[0]:9.3f} {ss:15.3f} | pair: {cells[0]:5.3f} "
                  f"{cells[1]:6.3f} {cells[2]:6.3f} {cells[3]:6.3f}", flush=True)


if __name__ == "__main__":
    main()
