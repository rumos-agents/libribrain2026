"""Brain-only (timing-free) evaluation of the component models of our pre-deadline submissions.

Conditions on LOCAL validation data (split 1 sessions present in data/work/mm):
  iso_raw    : every scored val word decoded INDEPENDENTLY from a 1 s window starting at its onset (one query at 0;
               no other onsets, no cross-window information) - the preprint's "isolated" setting (window still
               contains the next word's MEG)
  iso_splice : same, but MEG from the next word's onset on replaced by real pause MEG (no next-word response)
  iso_noise  : same windows replaced by Gaussian noise with the real windows' per-channel SD (noise-only benchmark)
  sent_real  : holdout-style sentence chunks (true onsets as queries), real MEG
  sent_noise : same chunks and onsets, MEG replaced by matched Gaussian noise (timing-only through our models)
Outputs per (model, condition) the 50-way log-softmax to analysis/cache/brainonly/<model>__<cond>.npy (resumable),
then prints top-1 / top-10 balanced accuracy (macro over words, tau 1 prior correction) for singles and ensembles.
Usage: python analysis/brain_only_eval.py [--sent-models name,name,...]
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from iso_expert import Splicer, load  # noqa: E402
from lb.common import SFREQ, VOCAB50_NORM  # noqa: E402
from lb.data import MAX_T, EvalSet, Index, collate, eval_units  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
W = int(SFREQ)
CACHE = os.path.join(ROOT, os.environ.get("CACHE_DIR", "analysis/cache/brainonly"))
K = "kaggle_runs/"
S = "server_runs/"
MODELS = {
    "base_s0": K + "full2-k1/plain/best.pt", "base_s1": K + "full2-k2/plain_seed1/best.pt", "base_s2": K + "full3-k4/plain_seed2/best.pt",
    "ph1": K + "full3-k4/ph1/best.pt", "ph1_10p_s0": K + "final-a/ph1_10p/best.pt", "ph1_10p_s1": K + "final-b/ph1_10p_seed1/best.pt",
    "ph_base_s0": S + "ph2x/ph_base_s0/best.pt", "ph_base_s1": S + "ph2x/ph_base_s1/best.pt",
    **{f"ph_fill_s{s}": S + f"fill/ph_fill_s{s}/best.pt" for s in range(10, 19)},
    "seed21": S + "curr2b/curr_ph_dur_emb_s21/best.pt",
    "expert0": "analysis/cache/iso_expert/expert.pt", "expert1": "analysis/cache/iso_expert1/expert.pt",
    "expert3": "analysis/cache/iso_expert3/expert.pt",
    "timing_only": K + "full2-k1/plain_zero_meg/best.pt",
    "phase1_s20": S + "curr1/curr_iso/last.pt", "phase1_s21": S + "curr1b/curr_iso_s21/last.pt",
    "seed22": S + "curr2c/curr_ph_dur_emb_s22/best.pt", "seed23": S + "curr2_s23/curr_ph_dur_emb_s23/best.pt",
    "seed24": S + "curr2_s24/curr_ph_dur_emb_s24/best.pt",
}
OLD6 = ["base_s0", "base_s1", "base_s2", "ph1", "ph1_10p_s0", "ph1_10p_s1"]
NEW10 = ["ph_base_s0", "ph_base_s1"] + [f"ph_fill_s{s}" for s in range(10, 18)]
ENSEMBLES = {
    "old6 (main / 0.667)": OLD6, "16 (old6+10 new ph)": OLD6 + NEW10, "ph14+seed21": OLD6[3:] + NEW10 + ["ph_fill_s18", "seed21"],
    "seed21": ["seed21"], "expert ensemble (0,1,3)": ["expert0", "expert1", "expert3"], "expert0": ["expert0"],
    "phase-1 ensemble (s20+s21)": ["phase1_s20", "phase1_s21"],
    "seed-21 recipe x4 (s21-s24, NOT eligible)": ["seed21", "seed22", "seed23", "seed24"],
    "ph14+seed21 + s22-s24 (NOT eligible)": OLD6[3:] + NEW10 + ["ph_fill_s18", "seed21", "seed22", "seed23", "seed24"],
    "phase-1 + expert ensemble": ["phase1_s20", "phase1_s21", "expert0", "expert1", "expert3"],
}
DEFAULT_SENT = OLD6 + ["ph_fill_s13", "ph_fill_s14", "seed21", "expert0", "timing_only"]


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def balacc(S_, y, k):
    kth = np.partition(-S_, k - 1, 1)[:, k - 1]
    h = -S_[np.arange(len(y)), y] <= kth
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def run(m, exs, bs=64, zero_meg=False):
    out = []
    with torch.no_grad():
        for i in range(0, len(exs), bs):
            b = collate(exs[i:i + bs])
            if zero_meg:
                b["x"] = torch.zeros_like(b["x"])
            lg = m(b).float()
            out.append(torch.log_softmax(lg[b["qmask"]], -1)[:, :50].numpy())
    return np.concatenate(out)


def main():
    sent_models = DEFAULT_SENT
    if "--sent-models" in sys.argv:
        sent_models = sys.argv[sys.argv.index("--sent-models") + 1].split(",")
    os.makedirs(CACHE, exist_ok=True)
    mmd = os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd)
          if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    ix.train_sess_allowed = None
    w = ix.w
    rng = np.random.default_rng(0)
    sp = Splicer(ix, rng)
    splits = [int(x) for x in os.environ.get("SPLITS", "1").split(",")]
    va = np.nonzero(np.isin(w["split"], splits) & ((w["onset"] * SFREQ + W) < ix.n_samples[w["sess"]]) & (w["v50"] >= 0))[0]
    if os.environ.get("UNSEEN_ONLY"):                  # whole unseen recordings only (no TIMIT/MOCHA zones)
        tk = np.array([ix.sessions[int(s_)]["task"] for s_ in w["sess"][va]])
        va = va[~(np.char.startswith(tk.astype(str), "TIMIT") | np.char.startswith(tk.astype(str), "MOCHA"))]
    LIM = int(os.environ.get("LIMIT", "0"))
    if LIM:
        va = va[:LIM]
    y_iso = w["v50"][va].astype(int)
    unit_iso = w["unit"][va]
    raw, spl = [], []
    for i in va:
        s = int(w["sess"][i])
        a = int(round(w["onset"][i] * SFREQ))
        x = np.asarray(sp.mmap(s)[:, a:a + W], dtype=np.float16)
        ex = dict(q=np.zeros(1, np.float32), y=np.array([w["label"][i]]), v50=np.array([w["v50"][i]]), subj=0)
        raw.append(dict(ex, x=x))
        e2 = sp.example(i)
        spl.append(dict(e2, x=e2["x"].astype(np.float16)))
    sd = np.stack([e["x"].astype(np.float32).std(1) for e in raw]).mean(0)
    noi = [dict(e, x=(rng.standard_normal(e["x"].shape) * sd[:, None]).astype(np.float16)) for e in raw]
    items = eval_units(ix, 1, "sentence") if any(sent_models) else []
    if LIM:
        items = items[:LIM // 4]
    sent_real, y_sent, unit_sent = [], [], []
    es = EvalSet(ix, items)
    for k_, it in enumerate(items):
        e = es.data[k_]
        sent_real.append(e)
        sl = it[3]
        q_on = w["onset"][sl].astype(np.float32) - np.float32(int(round(it[1] * SFREQ)) / SFREQ)
        a = int(round(it[1] * SFREQ))
        b_ = min(int(round(it[2] * SFREQ)), a + MAX_T)
        kept = np.arange(sl.start, sl.stop)[q_on < (b_ - a) / SFREQ - 0.05]
        assert len(kept) == len(e["q"]) and (w["v50"][kept] == e["v50"]).all()
        y_sent += list(w["v50"][kept])
        unit_sent += list(w["unit"][kept])
    y_sent, unit_sent = np.array(y_sent), np.array(unit_sent)
    sent_noise = [dict(e, x=(rng.standard_normal(e["x"].shape) * sd[:, None]).astype(np.float16)) for e in sent_real]
    print(f"local val: {len(va)} scored isolated words; {len(items)} sentence chunks, {int((y_sent >= 0).sum())} scored rows", flush=True)
    conds = {"iso_raw": raw, "iso_splice": spl, "iso_noise": noi, "sent_real": sent_real, "sent_noise": sent_noise}
    only = [x for x in os.environ.get("ONLY", "").split(",") if x]
    for name, path in MODELS.items():
        if only and name not in only:
            continue
        if not os.path.exists(os.path.join(ROOT, path)):
            print(f"  MISSING {name}: {path}", flush=True)
            continue
        todo = [c for c in conds if (not c.startswith("sent") or name in sent_models)
                and not os.path.exists(os.path.join(CACHE, f"{name}__{c}.npy"))]
        if not todo:
            continue
        m, ck = load(os.path.join(ROOT, path))
        zm = bool(ck["cfg"].get("zero_meg", False))
        for c in todo:
            try:
                np.save(os.path.join(CACHE, f"{name}__{c}.npy"), run(m, conds[c], zero_meg=zm))
                print(f"  {name:12s} {c} done", flush=True)
            except Exception as ex:                       # one bad cell must not kill the run
                print(f"  {name:12s} {c} FAILED: {ex!r}", flush=True)
    report(y_iso, unit_iso, y_sent, unit_sent)


def report(y_iso, unit_iso, y_sent, unit_sent):
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[x] for x in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    sc = y_sent >= 0
    def get(name, c):
        p = os.path.join(CACHE, f"{name}__{c}.npy")
        return lsm(np.load(p).astype(np.float64) - lp) if os.path.exists(p) else None
    def boot_sd(S_, y, unit, k, B=200):
        U = np.unique(unit)
        ro = {u: np.nonzero(unit == u)[0] for u in U}
        r = np.random.default_rng(0)
        return float(np.std([balacc(S_[bi], y[bi], k) for bi in
                             (np.concatenate([ro[u] for u in r.choice(U, len(U))]) for _ in range(B))]))
    print("\nbalanced accuracy (macro over words, tau 1) - top-1 / top-10;  chance 0.020 / 0.200")
    print(f"{'model / ensemble':26s} {'iso_raw':>15s} {'iso_splice':>15s} {'iso_noise':>15s} {'sent_real':>15s} {'sent_noise':>15s}")
    rows = {**{n: [n] for n in MODELS}, **ENSEMBLES}
    for label, mem in rows.items():
        cells = []
        for c in ("iso_raw", "iso_splice", "iso_noise", "sent_real", "sent_noise"):
            parts = [get(n, c) for n in mem]
            if any(p is None for p in parts):
                cells.append(f"{'-':>15s}")
                continue
            S_ = np.mean(parts, 0)
            yy = y_iso if c.startswith("iso") else y_sent[sc]
            S_ = S_ if c.startswith("iso") else S_[sc]
            cells.append(f"{balacc(S_, yy, 1):6.3f} / {balacc(S_, yy, 10):5.3f}")
        print(f"{label:26s} " + " ".join(cells), flush=True)
    for label in ("expert ensemble (0,1,3)", "seed21", "old6 (main / 0.667)"):
        parts = [get(n, "iso_splice") for n in ENSEMBLES[label]]
        if all(p is not None for p in parts):
            S_ = np.mean(parts, 0)
            print(f"bootstrap SD (iso_splice, by sentence unit) {label}: top-1 {boot_sd(S_, y_iso, unit_iso, 1):.3f}, "
                  f"top-10 {boot_sd(S_, y_iso, unit_iso, 10):.3f}")


if __name__ == "__main__":
    main()
