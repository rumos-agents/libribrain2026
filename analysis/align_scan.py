"""Label-free onset-alignment estimate for holdout sentences, calibrated on validation.

Query times are transformed as  q'_k = q_0 + delta + stretch * (q_k - q_0)  (MEG crop unchanged).
For each (delta, stretch) the model's mean confidence on the sentence words is computed:
  conf = mean over words of max_w p(w) over the FULL training vocabulary (no tau), and mean entropy.
Calibration: on validation (Sherlock1 ses-11 sentence starts) the true alignment is delta=0, stretch=1 -> the
confidence peak must be there (and accuracy peaks there too). Then the same scan on the holdout.
Usage: python analysis/align_scan.py <ckpt.pt>
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50_NORM  # noqa: E402
from lb.data import EvalSet, Index, collate, eval_units, load_holdout  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import bacc_at_k  # noqa: E402

DELTAS = [-0.20, -0.15, -0.10, -0.07, -0.04, -0.02, 0.0, 0.02, 0.04]
STRETCH = [0.8, 0.9, 1.0]


def run(model, exs, delta, stretch):
    xs = []
    for e in exs:
        q = e["q"].astype(np.float32)
        q2 = q[0] + delta + stretch * (q - q[0])
        xs.append(dict(e, q=q2.astype(np.float32)))
    conf, ent, lgs, ys = [], [], [], []
    with torch.no_grad():
        for k in range(0, len(xs), 32):
            bt = collate(xs[k:k + 32])
            full = model(bt).float()
            m = bt["qmask"]
            p = torch.softmax(full[m], -1)
            conf.append(p.max(-1).values.numpy())
            ent.append((-(p * torch.log(p + 1e-12)).sum(-1)).numpy())
            lgs.append(full[m][:, :50].numpy()); ys.append(bt["v50"][m].numpy())
    return np.concatenate(conf).mean(), np.concatenate(ent).mean(), np.concatenate(lgs), np.concatenate(ys)


def main():
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    sd = ck["model"]
    torch.manual_seed(0)
    model = build_model(ck["cfg"], sd["head.weight"].shape[0])
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
    model.eval()
    mm = os.path.join(ROOT, "data/work/mm")
    sids = ["Sherlock1_ses-10_run-1", "Sherlock1_ses-11_run-2"]
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}, mm)
    ix.train_sess_allowed = None
    vds = EvalSet(ix, eval_units(ix, 1, "sentstart"))
    val = [vds[i] for i in range(len(vds))]
    hold, _ = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    hs = hold[:-92]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    for name, exs, lab in (("VALIDATION (true alignment = 0 ms, 1.0)", val, True), ("HOLDOUT sentences", hs, False)):
        print(f"\n{name}: mean max-prob (x100) / mean entropy" + (" / BAcc@10 tau1" if lab else ""))
        print("   delta(ms) " + "".join(f"   stretch {s:<14}" for s in STRETCH))
        best = (-1, None)
        for d in DELTAS:
            row = []
            for s in STRETCH:
                c, e, lg, y = run(model, exs, d, s)
                cell = f"{100 * c:5.2f}/{e:4.2f}"
                if lab:
                    k = y >= 0
                    cell += f"/{bacc_at_k(lg[k] - lp, y[k], 10)[0]:.3f}"
                row.append(f"{cell:24s}")
                best = max(best, (c, (d, s)))
            print(f"   {1000 * d:+6.0f}    " + " ".join(row))
        print(f"   -> max confidence at delta {1000 * best[1][0]:+.0f} ms, stretch {best[1][1]}")


if __name__ == "__main__":
    main()
