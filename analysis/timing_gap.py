"""Why was our timing-only model (zero-MEG ViT) weaker than the Deep-2nd timing model (jordan-g1/pnpl-2026-verification)?

Trains THEIR small timing transformer (their code: 47 onset features, 2 layers x 64, class-weighted CE over the 50 words,
~70k parameters, CPU) on OUR training split and scores it on the SAME validation words for which our zero-MEG ViT has
cached predictions (analysis/cache/brainonly/timing_only__sent_real.npy; val = Sherlock1 ses-11 + Moth ses-29, chunks of
<= 8 words). Selection (early stopping) on our TEST split, so val stays untouched. Arms:
  ours      cached zero-MEG ViT (384 x 8, absolute onset times as sinusoids, per-word onset jitter sd 20 ms in training)
  nat       their model trained on whole native sentences
  chunk     their model trained on <= 8-word chunks (the format of our crops / our val)
  chunk_jit chunk + onset jitter N(0, 20 ms) in training (our augmentation)
  chunk_abs chunk, but input = sinusoids of absolute onset and remaining time (our input form) instead of gap features
Usage: THEIR=<repo>/paper/sec2_timing_model python analysis/timing_gap.py [arms=nat,chunk,chunk_jit,chunk_abs]
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ["THEIR"])
from learned_timing_models_v2.data import OTHER, Seq, build  # noqa: E402
from learned_timing_models_v2.models import metrics, predict, train  # noqa: E402

from lb.common import SFREQ  # noqa: E402
from lb.data import MAX_T, TAIL, EvalSet, Index, eval_units  # noqa: E402

OUT = os.path.join(ROOT, "analysis/cache/timing_gap")
F_ABS = np.logspace(np.log10(0.05), np.log10(60.0), 48) * 2 * np.pi      # the frequencies of our TimeEmbed


def mk(onset_abs, dur_last, v50, rec, task, jit=None):
    """One sequence from absolute onsets; clip = last onset + last duration + 1 s tail (what the holdout exposes)."""
    on = np.asarray(onset_abs, np.float64)
    clip = float(on[-1] - on[0] + max(float(dur_last), 1e-3) + TAIL)
    if jit is not None:
        on = np.sort(on + jit.normal(0, 0.02, len(on)))
    on = on - on[0]
    y = np.where(np.asarray(v50) >= 0, np.asarray(v50), OTHER).astype(np.int64)
    x1, x2 = build(on, clip)
    s = Seq(rec, task, "Moth" if task == "TheMoth" else "Sherlock" if task.startswith("Sherlock") else task, "", on, clip, y, x1, x2)
    rem = (clip - TAIL) - on
    s.xa = np.concatenate([np.sin(on[:, None] * F_ABS), np.cos(on[:, None] * F_ABS),
                           np.sin(rem[:, None] * F_ABS), np.cos(rem[:, None] * F_ABS)], 1).astype(np.float32)
    return s


def seqs_from(w, sessions, split, chunk, jit=None):
    """Sequences of one split from word arrays; chunk=None -> whole units, else runs of <= chunk words."""
    idx = np.nonzero(w["split"] == split)[0]
    u = w["unit"][idx]
    starts = np.r_[0, np.nonzero(np.diff(u))[0] + 1]
    ends = np.r_[starts[1:], len(idx)]
    out = []
    for a, b in zip(starts, ends):
        ii = idx[a:b]
        se = sessions[int(w["sess"][ii[0]])]
        step = len(ii) if chunk is None else chunk
        for c in range(0, len(ii), step):
            k = ii[c:c + step]
            out.append(mk(w["onset"][k], w["dur"][k[-1]], w["v50"][k], se["sid"], se["task"], jit))
    return out


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def rep(name, P, y, src):
    m = metrics(P, y)
    by = {s: metrics(P[src == s], y[src == s])["bal_top10"] for s in ("Sherlock", "Moth")}
    print(f"{name:34s} top-10 {m['bal_top10']:.3f}  top-1 {m['bal_top1']:.3f}  Sherlock {by['Sherlock']:.3f}  Moth {by['Moth']:.3f}  "
          f"rows {m['rows']}", flush=True)
    return m["bal_top10"]


def main():
    arms = (sys.argv[1] if len(sys.argv) > 1 else "nat,chunk,chunk_jit,chunk_abs").split(",")
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    w = {k: z[k] for k in z.files}
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    sessions = meta["sessions"]

    # ---- validation words in the exact order of our cached predictions (brain_only_eval.py, sentence chunks)
    mmd = os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd)
          if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    ix.train_sess_allowed = None
    items = eval_units(ix, 1, "sentence")
    val_chunk, n_cut = [], 0
    for it in items:
        sl = it[3]
        a = int(round(it[1] * SFREQ))
        b_ = min(int(round(it[2] * SFREQ)), a + MAX_T)
        q_on = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
        kept = np.arange(sl.start, sl.stop)[q_on < (b_ - a) / SFREQ - 0.05]
        n_cut += int(len(kept) < sl.stop - sl.start)
        se = ix.sessions[int(it[0])]
        val_chunk.append(mk(ix.w["onset"][kept], ix.w["dur"][kept[-1]], ix.w["v50"][kept], se["sid"], se["task"]))
    yv = np.concatenate([s.y for s in val_chunk])
    src = np.concatenate([[s.source] * s.n for s in val_chunk])
    sc = yv != OTHER
    ours = np.load(os.path.join(ROOT, "analysis/cache/brainonly/timing_only__sent_real.npy")).astype(np.float64)
    assert len(ours) == len(yv), (len(ours), len(yv))
    print(f"val: {len(val_chunk)} chunks ({n_cut} cut by the 6 s cap), {len(yv)} words, {int(sc.sum())} scored", flush=True)
    cnt = np.array([meta["train_counts"].get(v, 0) for v in meta["vocab"][:50]], float) + 1
    lp = np.log(cnt / cnt.sum())
    res = {}
    for tau in (0.0, 0.5, 0.75, 1.0, 1.25):
        res[f"ours_tau{tau}"] = rep(f"ours zero-MEG ViT, tau {tau}", np.exp(lsm(ours - tau * lp))[sc], yv[sc], src[sc])

    # ---- native validation sentences (their format), same recordings
    val_nat = seqs_from(ix.w, ix.sessions, 1, None)
    yn = np.concatenate([s.y for s in val_nat]); srcn = np.concatenate([[s.source] * s.n for s in val_nat]); scn = yn != OTHER

    def run(name, feat, tr, sel, cfg):
        t0 = time.time()
        r = train(cfg, tr, 30, 1729, sel, "cpu", patience=5,
                  log=lambda e: print(f"  {name} ep {e['epoch']} loss {e['train_loss']:.3f} sel {e['val_score']:.4f} {e['seconds']:.0f}s", flush=True))
        print(f"{name}: selected epoch {r['selected_epoch']}, {time.time() - t0:.0f} s, train seqs {len(tr)}", flush=True)
        pc = np.concatenate(predict(r["model"], val_chunk, feat, r["mean"], r["std"]))
        res[name + "@chunk"] = rep(f"{name} -> val chunks (same words)", pc[sc], yv[sc], src[sc])
        pn = np.concatenate(predict(r["model"], val_nat, feat, r["mean"], r["std"]))
        res[name + "@native"] = rep(f"{name} -> val whole sentences", pn[scn], yn[scn], srcn[scn])
        np.save(os.path.join(OUT, f"{name}__val_chunk.npy"), pc.astype(np.float32))
        json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    small = dict(arch="v1", feat="x2", loss="target", lr=7e-4, wd=1e-3, batch=96)
    tr_nat, te_nat = seqs_from(w, sessions, 0, None), seqs_from(w, sessions, 2, None)
    tr_ch, te_ch = seqs_from(w, sessions, 0, 8), seqs_from(w, sessions, 2, 8)
    print(f"train: {len(tr_nat)} sentences / {len(tr_ch)} chunks; selection (test split): {len(te_nat)} / {len(te_ch)}", flush=True)
    if "nat" in arms:
        run("nat", "x2", tr_nat, te_nat, small)
    if "chunk" in arms:
        run("chunk", "x2", tr_ch, te_ch, small)
    if "chunk_jit" in arms:
        run("chunk_jit", "x2", seqs_from(w, sessions, 0, 8, np.random.default_rng(0)), te_ch, small)
    if "chunk_abs" in arms:
        run("chunk_abs", "xa", tr_ch, te_ch,
            dict(arch="net", feat="xa", loss="target", d=128, layers=4, dropout=.1, lr=7e-4, wd=1e-3, batch=96, warmup=300, pos_emb=False))
    print("TIMING_GAP_DONE", flush=True)


if __name__ == "__main__":
    main()
