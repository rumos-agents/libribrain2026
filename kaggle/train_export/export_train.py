"""Kaggle kernel body: score all 17 single models on TRAINING sentences of a few sessions (holdout-style 'sentence'
chunks, every word a row, 6 s crop cap exactly as export_preds.py) -> per-model 50-way columns of the full-head
log-softmax, to measure per-model per-word strengths on much more data than val+test.
Writes /kaggle/working/train_per50.npz: per [M, n, 50] fp16, names, label, v50, gidx, lens, sess (per chunk).
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch

SRC = "/kaggle/temp_lb/src"
sys.path.insert(0, SRC)
from lb import build_index  # noqa: E402
from lb.common import SFREQ  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units, fetch_events, prepare_sessions  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import predict  # noqa: E402

SESSIONS = ['Sherlock1_ses-10_run-1', 'Sherlock4_ses-10_run-1', 'Sherlock8_ses-10_run-1', 'Sherlock7_ses-14_run-1',
            'Sherlock3_ses-1_run-1', 'Sherlock6_ses-3_run-1', 'Sherlock1_ses-5_run-1', 'Sherlock5_ses-7_run-1']
WORK, OUT = "/kaggle/temp_lb", "/kaggle/working"


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    dev = torch.device("cuda")
    sessions = json.load(open(os.path.join(SRC, "sessions.json")))
    events_dir, index_dir = os.path.join(WORK, "events"), os.path.join(WORK, "index")
    fetch_events(sessions, events_dir)
    build_index.build(events_dir, index_dir)
    meta = json.load(open(os.path.join(index_dir, "index.json")))
    sel = [s for s in meta["sessions"] if s["sid"] in SESSIONS and s.get("subject", "0") == "0"]
    assert len(sel) == len(SESSIONS), [s["sid"] for s in sel]
    ns = prepare_sessions(sel, os.path.join(WORK, "h5"), os.path.join(WORK, "mm"), threads=6, log=log)
    ix = Index(index_dir, ns, os.path.join(WORK, "mm"))
    ix.train_sess_allowed = None
    log(f"data ready, {len(ix.w['onset'])} usable words")
    items, lens, sess_of, wi = [], [], [], []
    for it in eval_units(ix, 0, "sentence"):
        sess, t0_, t1_, sl = it
        a = int(round(t0_ * SFREQ))
        b = min(int(round(t1_ * SFREQ)), a + MAX_T)
        q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
        kept = np.arange(sl.start, sl.stop)[q < (b - a) / SFREQ - 0.05]
        items.append(it)
        lens.append(len(kept))
        sess_of.append(ix.sessions[int(sess)]["sid"])
        wi += list(kept)
    wi = np.array(wi)
    log(f"{len(items)} chunks, {len(wi)} rows, {int((ix.w['v50'][wi] >= 0).sum())} competition words")
    ck_dir = os.path.dirname(glob.glob("/kaggle/input/**/m00.pt", recursive=True)[0])
    names = sorted(f for f in os.listdir(ck_dir) if f.endswith(".pt"))
    models = []
    for f in names:
        ck = torch.load(os.path.join(ck_dir, f), map_location="cpu", weights_only=False)
        sd = ck["model"]
        torch.manual_seed(0)
        m = build_model(ck["cfg"], sd["head.weight"].shape[0]).to(dev)
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
        models.append((m, bool(ck["cfg"].get("zero_meg", False))))
    log(f"loaded {len(models)} models from {ck_dir}")
    per = [[] for _ in models]
    starts = np.r_[0, np.cumsum(lens)]
    by = {}
    for i, it in enumerate(items):
        by.setdefault(int(it[0]), []).append(i)
    order = []
    for sess, idx in by.items():                         # one session at a time keeps RAM bounded
        ds = EvalSet(ix, [items[i] for i in idx])
        dl = torch.utils.data.DataLoader(ds, batch_size=32, collate_fn=collate)
        rows = np.concatenate([wi[starts[i]:starts[i + 1]] for i in idx])
        for j, (m, zm) in enumerate(models):
            with torch.no_grad():
                lg, yv = predict(m, dl, dev, True, slice(None), zm)
            assert len(lg) == len(rows) and (yv == ix.w["v50"][rows]).all()
            per[j].append(lsm(lg.astype(np.float64))[:, :50].astype(np.float16))
        order += idx
        del ds, dl
        log(f"session {ix.sessions[sess]['sid']} done ({len(idx)} chunks)")
    rows = np.concatenate([wi[starts[i]:starts[i + 1]] for i in order])
    np.savez_compressed(os.path.join(OUT, "train_per50.npz"), per=np.stack([np.concatenate(p) for p in per]),
                        names=np.array(names), label=ix.w["label"][rows], v50=ix.w["v50"][rows],
                        gidx=ix.gidx[rows], lens=np.array([lens[i] for i in order]),
                        sess=np.array([sess_of[i] for i in order]))
    log("ALL_DONE")


if __name__ == "__main__":
    main()
