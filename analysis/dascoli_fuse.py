"""Does the d'Ascoli model (3 s MEG from onset, no onset timing input) add to our timing-only model?
Same Sherlock1 ses-11 tokens as analysis/dascoli_compare.py; metric = top-10 among the 47 candidates (macro).
score = log_softmax(timing, over the 47) + w * zscore_row(d'Ascoli cosine scores); w chosen on a random half,
reported on the other half. Also the reverse view: our base MEG+timing sentence model + d'Ascoli.
Usage: python analysis/dascoli_fuse.py <dascoli val_word_scores.npz> timing=<ckpt> [other=<ckpt> ...]
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import dascoli_compare as dc  # noqa: E402

GRID = (0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)


def main():
    captured = {}
    orig_report = None

    def capture(name, s):
        captured[name] = s

    # reuse dascoli_compare's alignment + model running, but capture the score matrices instead of printing
    dc_main_src = open(dc.__file__).read()
    assert "def report(name, s):" in dc_main_src
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    orig_pair = dc.pair_score
    dc.pair_score = lambda *a, **k: (0.0, 0.0, 0.0, 0)
    orig_acc = dc.acc10_macro
    state = {}

    def acc_hook(s, y, cand):
        state.setdefault("y", y)
        state["cand"] = cand
        state.setdefault("mats", []).append(s.copy())
        return orig_acc(s, y, cand)

    dc.acc10_macro = acc_hook
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dc.main()
    names = [ln.split(" acc10_47")[0].strip() for ln in buf.getvalue().splitlines() if "acc10_47" in ln
             and not ln.startswith("aligned")]
    mats = dict(zip(names, state["mats"]))
    y, cand = state["y"], state["cand"]
    dc.pair_score, dc.acc10_macro = orig_pair, orig_acc
    D = mats["dascoli (3 s, MEG only)"][:, cand]
    D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
    half = np.random.default_rng(0).random(len(y)) < 0.5
    for base in [n for n in names if n.endswith("[sentence]")]:
        B = mats[base][:, cand]
        B = B - np.log(np.exp(B - B.max(1, keepdims=True)).sum(1, keepdims=True)) - B.max(1, keepdims=True)
        res = []
        for w in GRID:
            s = np.full((len(y), 50), np.nan)
            s[:, cand] = B + w * D
            res.append((w, orig_acc(s[half], y[half], cand), orig_acc(s[~half], y[~half], cand), orig_acc(s, y, cand)))
        wb = max(res, key=lambda r: r[1])
        print(f"{base:28s} + w x dascoli: " + " ".join(f"w{r[0]}:{r[3]:.3f}" for r in res)
              + f" | w on half A = {wb[0]} -> half B {wb[2]:.3f} vs alone {res[0][2]:.3f}", flush=True)


if __name__ == "__main__":
    main()
