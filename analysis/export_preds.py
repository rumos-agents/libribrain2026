"""(per-model variant: PER_MODEL=1 saves each model's 50-way log-softmax of the full head as [M, n, 50])
Export full-vocabulary predictions on ALL validation + test sentence rows (holdout-style crops, every word a row).

For a group of checkpoints (averaged log-softmax over the full 2001-way head), writes an npz with:
  logp  [n, 2001] float16  mean log-softmax (no prior correction)
  label [n] vocabulary id (2000 = <rare>), v50 [n] competition id or -1, gidx [n] row in index.npz,
  lens  [chunks] rows per chunk, split [chunks] (1 val / 2 test), task [chunks]
Rows follow eval_units(..., "sentence") order per split, with the 6 s crop cap applied exactly as make_example does.
Runs where the memmaps of all sessions are (server). Usage:
  python analysis/export_preds.py out.npz ckpt1 [ckpt2 ...]
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import SFREQ  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.train import predict  # noqa: E402


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    out, ckpts = sys.argv[1], sys.argv[2:]
    mm = os.path.join(ROOT, "work/mm") if os.path.isdir(os.path.join(ROOT, "work/mm")) else os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mm, f), mmap_mode="r").shape[1] for f in os.listdir(mm)
          if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    ix.train_sess_allowed = None
    items, lens, splits, tasks, wi = [], [], [], [], []
    for sp in (1, 2):
        for it in eval_units(ix, sp, os.environ.get("EXPORT_MODE", "sentence")):
            sess, t0, t1, sl = it
            a = int(round(t0 * SFREQ))
            b = min(int(round(t1 * SFREQ)), a + MAX_T)
            q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
            kept = np.arange(sl.start, sl.stop)[q < (b - a) / SFREQ - 0.05]
            items.append(it)
            lens.append(len(kept))
            splits.append(sp)
            tasks.append(ix.sessions[int(sess)]["task"])
            wi += list(kept)
    wi = np.array(wi)
    print(f"{len(items)} chunks, {len(wi)} rows ({int((ix.w['v50'][wi] >= 0).sum())} competition words)", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dl = torch.utils.data.DataLoader(EvalSet(ix, items), batch_size=32, collate_fn=collate)
    acc, per = None, []
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        torch.manual_seed(0)
        m = build_model(ck["cfg"], sd["head.weight"].shape[0]).to(dev)
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
        with torch.no_grad():
            lg, yv = predict(m, dl, dev, dev.type == "cuda", slice(None), bool(ck["cfg"].get("zero_meg", False)))
        assert len(lg) == len(wi) and (yv == ix.w["v50"][wi]).all()
        l = lsm(lg.astype(np.float64))
        acc = l if acc is None else acc + l
        per.append(l[:, :50].astype(np.float32))
        print(f"  {p} done", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    logp = lsm(acc / len(ckpts))
    if os.environ.get("PER_MODEL"):
        np.savez_compressed(out.replace(".npz", "_per50.npz"), per=np.stack(per), names=np.array(ckpts))
    np.savez_compressed(out, logp=logp.astype(np.float16), label=ix.w["label"][wi], v50=ix.w["v50"][wi],
                        gidx=ix.gidx[wi], lens=np.array(lens), split=np.array(splits), task=np.array(tasks))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
