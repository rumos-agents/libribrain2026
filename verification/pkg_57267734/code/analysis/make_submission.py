"""Build a holdout submission CSV locally (CPU) from one or more checkpoints: average of per-model
log-softmax over the 50 words, then minus tau * log train prior, separately for sentence rows (tau_sent)
and isolated-word rows (tau_word); softmax -> probabilities. Writes the CSV; never submits.
Usage: python analysis/make_submission.py --out sub.csv --tau-sent 0.75 --tau-word 0.5 ck1.pt [ck2.pt ...]
Ensemble with an external scorer (e.g. d'Ascoli cosine scores, [960, 50] in VOCAB50 order):
  --extra-scores holdout_dascoli_scores.npz --extra-w-sent 1.0 --extra-w-word 0.5
adds w * (row z-scored external scores) to the prior-corrected log-probabilities (rank-level late fusion)."""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import collate, load_holdout  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import SCORE, predict, write_submission  # noqa: E402


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau-sent", type=float, default=0.75)
    ap.add_argument("--tau-word", type=float, default=0.5)
    ap.add_argument("--taus", default="", help="comma list: one CSV per tau (same tau for both sources)")
    ap.add_argument("--word-ckpts", default="", help="comma list: separate checkpoints for the isolated-word rows")
    ap.add_argument("--shift-sent", type=float, default=0.0, help="seconds to move holdout sentence onsets earlier")
    ap.add_argument("--extra-scores", default="", help="npz with key 'scores' [960, 50], VOCAB50 column order")
    ap.add_argument("--extra-w-sent", type=float, default=0.0)
    ap.add_argument("--extra-w-word", type=float, default=0.0)
    ap.add_argument("--extra-min-avail", type=float, default=0.0, help="apply external scores only to rows with "
                    "at least this many seconds of MEG after the word onset (npz key avail_s)")
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    exs, n_rows = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    n_sent = n_rows - 92
    if a.shift_sent:                                  # move every holdout SENTENCE onset earlier by this many s
        for e in exs[:-92]:
            e["q"] = (e["q"] - a.shift_sent).astype(np.float32)
        print(f"  sentence onsets shifted by -{a.shift_sent * 1000:.0f} ms")
    dl = torch.utils.data.DataLoader(exs, batch_size=16, collate_fn=collate, shuffle=False)
    def ensemble(paths):
        tot = np.zeros((n_rows, 50))
        for p in paths:
            tot += one(p)
        return tot / len(paths)

    def one(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        n_out = (sd["head.weight"] if "head.weight" in sd else sd["lin.weight"]).shape[0]
        torch.manual_seed(0)
        m = build_model(ck["cfg"], n_out)
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
        with torch.no_grad():
            lg, _ = predict(m, dl, torch.device("cpu"), False, SCORE, bool(ck["cfg"].get("zero_meg", False)))
        assert len(lg) == n_rows
        print(f"  {p}: step {ck.get('step')}, val_score {ck['metrics'].get('val_score'):.4f}, "
              f"val_word t1 {ck['metrics'].get('val_word/tau1.0/bacc10', float('nan')):.4f}", flush=True)
        return lsm(lg)

    acc = ensemble(a.ckpts)
    if a.word_ckpts:                                  # isolated-word rows from their own checkpoints
        acc[n_sent:] = ensemble(a.word_ckpts.split(","))[n_sent:]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    pairs = [(a.tau_sent, a.tau_word)] if not a.taus else [(float(t), float(t)) for t in a.taus.split(",")]
    for ts, tw in pairs:
        out = a.out if len(pairs) == 1 else a.out.replace(".csv", f"_tau{ts:g}.csv")
        tau = np.r_[np.full(n_sent, ts), np.full(n_rows - n_sent, tw)][:, None]
        s = acc - tau * lp
        if a.extra_scores:                            # late fusion with an external scorer
            D = np.load(a.extra_scores)["scores"].astype(np.float64)
            assert D.shape == (n_rows, 50), D.shape
            D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
            wx = np.r_[np.full(n_sent, a.extra_w_sent), np.full(n_rows - n_sent, a.extra_w_word)][:, None]
            if a.extra_min_avail > 0:
                av = np.load(a.extra_scores)["avail_s"].astype(np.float64)
                wx = wx * (av >= a.extra_min_avail)[:, None]
                print(f"  external scores only where avail_s >= {a.extra_min_avail}: {(av[:n_sent] >= a.extra_min_avail).mean():.2f} of sentence rows")
            s = s + wx * D
            print(f"  + external scores {a.extra_scores}: w_sent {a.extra_w_sent}, w_word {a.extra_w_word}")
        pr = np.exp(s - s.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        write_submission(out, pr)
        top10 = np.argsort(-pr, 1)[:, :10]
        for name, sl in (("sentence", slice(0, n_sent)), ("isolated", slice(n_sent, None))):
            c10 = np.bincount(top10[sl].ravel(), minlength=50)
            print(f"  {name}: distinct top-1 {len(np.unique(pr[sl].argmax(1)))}, words never in a top-10 {(c10 == 0).sum()}")
        print(f"wrote {out} ({n_rows} rows, tau_sent {ts}, tau_word {tw}, {len(a.ckpts)} model(s))")


if __name__ == "__main__":
    main()
