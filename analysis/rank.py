"""Capacity diagnostics for a trained checkpoint: effective rank of every 2-D weight matrix.

Effective rank = exp(entropy of normalised singular values) (Roy & Vetterli 2007); also the number of
singular values needed for 90% / 99% of the squared spectrum. A layer using a small fraction of its
available rank suggests excess width; layers near full rank suggest width is binding.
Usage: python analysis/rank.py <best.pt> [<best.pt> ...]
"""
import sys

import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lb.model import build_model  # noqa: E402


def eff_rank(w):
    s = np.linalg.svd(w, compute_uv=False)
    p = s / s.sum()
    er = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    e = np.cumsum(s ** 2) / (s ** 2).sum()
    return er, int(np.searchsorted(e, 0.90) + 1), int(np.searchsorted(e, 0.99) + 1), min(w.shape)


def main():
    for path in sys.argv[1:]:
        ck = torch.load(path, map_location="cpu")
        sd, cfg = ck["model"], ck["cfg"]
        n_out = sd["head.weight"].shape[0] if "head.weight" in sd else sd["lin.weight"].shape[0]
        torch.manual_seed(cfg.get("seed", 0))          # same seed + build order as lb.train.run -> W0
        sd0 = build_model(cfg, n_out).state_dict()
        print(f"\n== {path} (step {ck.get('step')})")
        print(f" {'param':48s} {'shape':>12s} | W: effrank/max | dW=W-W0: effrank r90 r99 max  ratio | |dW|/|W0|")
        fr, frd = [], []
        for k, v in sd.items():
            if v.ndim < 2 or v.numel() < 1000:
                continue
            w = v.float().reshape(v.shape[0], -1).numpy()
            w0 = sd0[k].float().reshape(v.shape[0], -1).numpy()
            er, _, _, mx = eff_rank(w)
            erd, r90, r99, _ = eff_rank(w - w0)
            fr.append(er / mx)
            frd.append(erd / mx)
            print(f" {k:48s} {str(tuple(v.shape)):>12s} |     {er / mx:.2f}      |   {erd:6.1f} {r90:4d} {r99:4d} {mx:4d}  {erd / mx:.2f} |"
                  f"   {np.linalg.norm(w - w0) / np.linalg.norm(w0):.2f}")
        print(f" mean effrank/max: W {np.mean(fr):.2f}, dW {np.mean(frd):.2f}")


if __name__ == "__main__":
    main()
