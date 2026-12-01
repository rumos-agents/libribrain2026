"""Calibrate the disagreement term on the TRAINING-crop scale (server, CPU): mean soft top-10 agreement A_train of
each model with seed 21 on the first N batches of the deterministic phase-2 crop sequence (crop_seed of
configs/server_divc2.json), the same quantity the training loss sees. Models: control seeds 22-24 (no div term) and the
10 soft-top-10 chain models. Writes runs/divc_calib/a_train.json {name: A}. Pair with d_val(model, seed 21) from
analysis/eval_divchain.py (local) to fit d_val = a + b * A_train.
Usage (server): CUDA_VISIBLE_DEVICES= python analysis/calib_div_train.py [batches=1500]
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb import train as T  # noqa: E402
from lb.data import Index, TrainCrops, collate  # noqa: E402

R = "/home/agent/libribrain2026/runs/"
MODELS = {"s21": R + "curr2b/curr_ph_dur_emb_s21/best.pt", "s22": R + "curr2c/curr_ph_dur_emb_s22/best.pt",
          "s23": R + "curr2_s23/curr_ph_dur_emb_s23/best.pt", "s24": R + "curr2_s24/curr_ph_dur_emb_s24/best.pt",
          **{f"c{s}": R + f"divc2/p2_s{s}/best.pt" for s in range(31, 41)}}


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    cfg = json.load(open(os.path.join(ROOT, "configs/server_divc2.json")))
    run = cfg["runs"][1]                                      # a chain run: same crop settings as training
    mmd = os.path.join(ROOT, "work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd) if f.endswith(".npy")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    ix.train_sess_allowed = None
    ds = TrainCrops(ix, mix=run.get("mix"), seed=int(cfg["crop_seed"]), buffer_sessions=cfg.get("buffer_sessions", 8),
                    crops_per_unit=cfg.get("crops_per_unit", 4.0), jitter=cfg.get("crop_jitter", 0.04),
                    q_jitter=cfg.get("q_jitter", 0.02), q_shift=cfg.get("q_shift", 0.0),
                    splice_single=bool(run.get("splice_single", False)))
    ds.deterministic = True
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], collate_fn=collate, num_workers=4,
                                     multiprocessing_context="fork")
    tr_ = (ix.w["split"] == 0) & (ix.w["v50"] >= 0)
    cnt_ = np.bincount(ix.w["v50"][tr_], minlength=50).astype(np.float64) + 1
    prior = torch.tensor(np.log(cnt_ / cnt_.sum()), dtype=torch.float32)
    models = {n: T._load_ref(p, torch.device("cpu")) for n, p in MODELS.items()}
    acc = {n: 0.0 for n in models if n != "s21"}
    k = 0
    os.makedirs(os.path.join(ROOT, "runs/divc_calib"), exist_ok=True)
    with torch.no_grad():
        for b in dl:
            mq = b["qmask"]
            S = {n: T._soft10(m(b).float()[mq][:, :50], prior, 0.5) for n, m in models.items()}
            for n in acc:
                acc[n] += float(((S[n] * S["s21"]).sum(-1) / 10).mean())
            k += 1
            if k % 100 == 0:
                json.dump({n: v / k for n, v in acc.items()} | {"_batches": k},
                          open(os.path.join(ROOT, "runs/divc_calib/a_train.json"), "w"), indent=1)
                print(f"{k}/{nb}", flush=True)
            if k >= nb:
                break
    json.dump({n: v / k for n, v in acc.items()} | {"_batches": k, "_done": True},
              open(os.path.join(ROOT, "runs/divc_calib/a_train.json"), "w"), indent=1)
    print("CALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
