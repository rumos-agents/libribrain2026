"""Re-evaluate a checkpoint locally (CPU) on the val units of the locally available sessions and save
val_preds like training does. Usage: python analysis/eval_local.py <best.pt> <out.npz> [session ...]
Default sessions: Sherlock1 ses-10 (train, unused) + Sherlock1 ses-11 (val)."""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.data import EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import SCORE, evaluate  # noqa: E402


def main():
    ck_path, out = sys.argv[1], sys.argv[2]
    sids = sys.argv[3:] or ["Sherlock1_ses-10_run-1", "Sherlock1_ses-11_run-2"]
    mm = os.path.join(ROOT, "data/work/mm")
    ns = {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1] for s in sids}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    ck = torch.load(ck_path, map_location="cpu")
    cfg = ck["cfg"]
    sd = ck["model"]
    n_out = (sd["head.weight"] if "head.weight" in sd else sd["lin.weight"]).shape[0]
    torch.manual_seed(0)
    model = build_model(cfg, n_out)
    model.load_state_dict(ck["model"])
    model.eval()
    sets = {}
    for mode in ("sentstart", "sentence", "word"):
        items = eval_units(ix, 1, mode)
        sets[f"val_{mode}"] = (items, torch.utils.data.DataLoader(EvalSet(ix, items), batch_size=32, collate_fn=collate))
    lp = np.log(ix.label_prior[:50] / ix.label_prior[:50].sum())
    preds = {}
    with torch.no_grad():
        r = evaluate(model, ix, sets, torch.device("cpu"), False, lp, SCORE, bool(cfg.get("zero_meg", False)),
                     preds=preds)
    np.savez_compressed(out, step=ck.get("step", -1), **preds)
    t = cfg.get("select_tau", 0.0)
    print(json.dumps({k: round(v, 4) for k, v in r.items() if isinstance(v, float) and (f"tau{t}/bacc" in k) and k.count("/") == 2}))


if __name__ == "__main__":
    main()
