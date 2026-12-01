"""Train vs val word identity beyond duration (memorisation of the MEG word code), on local sessions (CPU).

Isolated 1 s windows (eval mode 'word') of competition words, scored with the duration-matched pairwise test of
analysis/pair_identity.py, separately for
  train : sub-0 TRAIN-split tokens from Sherlock2 ses-1..3 (seen in training, incl. as single-word crops),
  val_S : Sherlock1 ses-11 (val; for broad-trained runs its TEXT was heard by other subjects),
  val_M : TheMoth ses-29 (val for every run).
Usage: python analysis/pair_identity_local.py name=ckpt.pt [...]
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from lb.data import EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import SCORE, predict  # noqa: E402
from pair_identity import features, pair_score  # noqa: E402

SETS = {"train": (0, ["Sherlock2_ses-1_run-1", "Sherlock2_ses-2_run-1", "Sherlock2_ses-3_run-1"]),
        "val_S": (1, ["Sherlock1_ses-11_run-2"]),
        "val_M": (1, ["TheMoth_ses-29_run-1"])}


def main():
    torch.set_num_threads(8)
    mm = os.path.join(ROOT, "data/work/mm")
    sids = sorted({s for _, ss in SETS.values() for s in ss})
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1]
                                                  for s in sids}, mm)
    ix.train_sess_allowed = None
    sid_of = {i: s["sid"] for i, s in enumerate(ix.sessions)}
    dur, nxt, unit = features()
    data = {}
    for name, (split, ss) in SETS.items():
        items = [it for it in eval_units(ix, split, "word") if sid_of[it[0]] in ss]
        items = [it for it in items if not np.isnan(nxt[ix.gidx[it[3].start]])]
        widx = np.array([it[3].start for it in items])
        dl = torch.utils.data.DataLoader(EvalSet(ix, items), batch_size=64, collate_fn=collate)
        data[name] = (widx, dl)
        print(f"{name}: {len(items)} tokens from {ss}", flush=True)
    rng = np.random.default_rng(0)
    print(f"{'run':20s} " + " ".join(f"{n:>22s}" for n in SETS))
    for arg in sys.argv[1:]:
        rname, p = arg.split("=", 1)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        n_out = (sd["head.weight"] if "head.weight" in sd else sd["lin.weight"]).shape[0]
        torch.manual_seed(0)
        model = build_model(ck["cfg"], n_out)
        model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ph_head.")})
        cells = []
        for name, (widx, dl) in data.items():
            with torch.no_grad():
                lg, y = predict(model, dl, torch.device("cpu"), False, SCORE, bool(ck["cfg"].get("zero_meg", False)))
            assert (y == ix.w["v50"][widx]).all()
            gw = ix.gidx[widx]                                            # rows of index.npz for the features
            m, lo, hi, _ = pair_score(lg.astype(float), y, dur[gw], nxt[gw], unit[gw], True, rng, 200)
            cells.append(f"{m:.3f} [{lo:.3f},{hi:.3f}]")
        print(f"{rname:20s} " + " ".join(f"{c:>22s}" for c in cells) + f"   (step {ck.get('step')})", flush=True)


if __name__ == "__main__":
    main()
