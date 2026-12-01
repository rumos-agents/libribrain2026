"""Score the 17 single models on TRAINING sentences of many sessions, streaming (Kaggle or server).

Env: LB_MODE kaggle|server. kaggle: download sessions in batches of 8 (next batch prefetched while the GPU scores the
current one), delete their memmaps after scoring, stop starting new batches after LB_BUDGET_S seconds.
server: memmaps already in work/mm, index in data/index. Sessions: LB_SESSIONS (json list of sids) in order.
Checkpoints: LB_CKPTS (json list of paths, in model order). Output: LB_OUT/sess/<sid>.npz (per [M, n, 50] fp16 =
50 competition columns of the full-head log-softmax, label, v50, gidx, lens) -- same chunking as export_preds.py.
"""
import json
import os
import shutil
import sys
import threading
import time

import numpy as np
import torch

SRC = os.environ.get("LB_SRC", "/kaggle/temp_lb/src")
sys.path.insert(0, SRC)
from lb import build_index  # noqa: E402
from lb.common import SFREQ  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units, fetch_events, prepare_sessions  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import predict  # noqa: E402

MODE = os.environ.get("LB_MODE", "kaggle")
OUT = os.environ.get("LB_OUT", "/kaggle/working")
BUDGET = float(os.environ.get("LB_BUDGET_S", "1e9"))
BATCH = 8


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    dev = torch.device("cuda")
    sids = json.loads(os.environ["LB_SESSIONS"]) if os.environ.get("LB_SESSIONS", "").startswith("[") else \
        json.load(open(os.environ["LB_SESSIONS"]))
    ckpts = json.load(open(os.environ["LB_CKPTS"]))
    os.makedirs(os.path.join(OUT, "sess"), exist_ok=True)
    sids = [s for s in sids if not os.path.exists(os.path.join(OUT, "sess", s + ".npz"))]
    if MODE == "kaggle":
        work = "/kaggle/temp_lb"
        index_dir, mm_dir = os.path.join(work, "index"), os.path.join(work, "mm")
        sessions = json.load(open(os.path.join(SRC, "sessions.json")))
        fetch_events(sessions, os.path.join(work, "events"))
        build_index.build(os.path.join(work, "events"), index_dir)
    else:
        root = SRC
        index_dir, mm_dir = os.path.join(root, "data/index"), os.path.join(root, "work/mm")
    meta = json.load(open(os.path.join(index_dir, "index.json")))
    by_sid = {s["sid"]: s for s in meta["sessions"] if s.get("subject", "0") == "0"}
    models = []
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        torch.manual_seed(0)
        m = build_model(ck["cfg"], sd["head.weight"].shape[0]).to(dev)
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
        models.append((m, bool(ck["cfg"].get("zero_meg", False))))
    log(f"{len(models)} models loaded; {len(sids)} sessions to score")
    batches = [sids[i:i + BATCH] for i in range(0, len(sids), BATCH)]

    def prep(b, res):
        if MODE == "kaggle":
            res["ns"] = prepare_sessions([by_sid[s] for s in b], os.path.join(work, "h5"), mm_dir, threads=6,
                                         log=lambda *_: None)
        else:
            res["ns"] = {s: np.load(os.path.join(mm_dir, s + ".npy"), mmap_mode="r").shape[1] for s in b}

    nxt = {}
    th = threading.Thread(target=prep, args=(batches[0], nxt)) if batches else None
    if th:
        th.start()
    for bi, b in enumerate(batches):
        th.join()
        cur = nxt
        if bi + 1 < len(batches) and time.time() - t0 < BUDGET:
            nxt = {}
            th = threading.Thread(target=prep, args=(batches[bi + 1], nxt))
            th.start()
        else:
            th = None
        ix = Index(index_dir, cur["ns"], mm_dir)
        ix.train_sess_allowed = None
        for it_sess in sorted({int(it[0]) for it in eval_units(ix, 0, "sentence")}):
            sid = ix.sessions[it_sess]["sid"]
            items = [it for it in eval_units(ix, 0, "sentence") if int(it[0]) == it_sess]
            lens, wi = [], []
            for it in items:
                _, t0_, t1_, sl = it
                a = int(round(t0_ * SFREQ))
                bb = min(int(round(t1_ * SFREQ)), a + MAX_T)
                q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
                kept = np.arange(sl.start, sl.stop)[q < (bb - a) / SFREQ - 0.05]
                lens.append(len(kept))
                wi += list(kept)
            wi = np.array(wi, dtype=np.int64)
            dl = torch.utils.data.DataLoader(EvalSet(ix, items), batch_size=64, collate_fn=collate)
            per = []
            for m, zm in models:
                with torch.no_grad():
                    lg, yv = predict(m, dl, dev, True, slice(None), zm)
                assert len(lg) == len(wi) and (yv == ix.w["v50"][wi]).all()
                per.append(lsm(lg.astype(np.float64))[:, :50].astype(np.float16))
            np.savez_compressed(os.path.join(OUT, "sess", sid + ".npz"), per=np.stack(per), label=ix.w["label"][wi],
                                v50=ix.w["v50"][wi], gidx=ix.gidx[wi], lens=np.array(lens))
            log(f"batch {bi + 1}/{len(batches)}: {sid} {len(wi)} rows")
        if MODE == "kaggle":
            for s in b:
                p = os.path.join(mm_dir, s + ".npy")
                if os.path.exists(p):
                    os.remove(p)
        if th is None:
            break
    done = sorted(f[:-4] for f in os.listdir(os.path.join(OUT, "sess")))
    json.dump(done, open(os.path.join(OUT, "done_sessions.json"), "w"))
    log(f"ALL_DONE {len(done)} sessions scored")


if __name__ == "__main__":
    main()
