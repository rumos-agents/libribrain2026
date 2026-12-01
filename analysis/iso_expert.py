"""Isolated-word expert, trained on the LOCAL CPU.

Isolated-word processing (holdout format: 1 s window from the word onset, nothing else heard): for every word, take
the 1 s window from its onset; if the NEXT word starts inside the window, replace everything from that next onset on
with MEG from a real pause (>= 1 s silence) of the same session -> no next-word response and no zero edge that would
leak the word's duration. Validation words (split 1, local val session) are processed the same way = fair proxy.
Steps: (1) baseline: existing models on spliced val words; (2) fine-tune INIT checkpoint on spliced train words
(full 2001-way CE) for a time budget; (3) evaluate the expert alone and averaged with the old 6; (4) holdout isolated
rows: coverage stats + per-row log-probs saved for submission variants.
Usage: python analysis/iso_expert.py [minutes=35]
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import SFREQ, VOCAB50_NORM  # noqa: E402
from lb.data import Index, collate, load_holdout  # noqa: E402
from lb.model import build_model  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
W = int(SFREQ)                       # 1 s window
OLD6 = ["kaggle_runs/full2-k1/plain/best.pt", "kaggle_runs/full2-k2/plain_seed1/best.pt", "kaggle_runs/full3-k4/plain_seed2/best.pt",
        "kaggle_runs/full3-k4/ph1/best.pt", "kaggle_runs/final-a/ph1_10p/best.pt", "kaggle_runs/final-b/ph1_10p_seed1/best.pt"]
INIT = os.environ.get("INIT", "kaggle_runs/final-a/ph1_10p/best.pt")
OUT = os.path.join(ROOT, os.environ.get("OUT", "analysis/cache/iso_expert"))


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def macro(s, y):
    k = np.partition(-s, 9, 1)[:, 9]
    h = -s[np.arange(len(y)), y] <= k
    return float(np.mean([h[y == c].mean() for c in np.unique(y)]))


def load(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"]
    torch.manual_seed(0)
    m = build_model(ck["cfg"], sd["head.weight"].shape[0])
    m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
    return m.eval(), ck


class Splicer:
    def __init__(self, ix, rng):
        self.ix, self.rng, self.mm, self.sil = ix, rng, {}, {}
        w = ix.w
        for s in np.unique(w["sess"]):
            r = np.nonzero(w["sess"] == s)[0]
            on, off = w["onset"][r], w["onset"][r] + w["dur"][r]
            gap_s, gap_e = off[:-1] + 0.15, on[1:] - 0.05
            ok = gap_e - gap_s >= 0.8
            self.sil[int(s)] = np.stack([gap_s[ok], gap_e[ok]], 1)
        self.next_on = np.r_[w["onset"][1:], np.inf]
        self.next_on[np.r_[w["sess"][1:] != w["sess"][:-1], True]] = np.inf

    def mmap(self, s):
        if s not in self.mm:
            self.mm[s] = self.ix.memmap(s)
        return self.mm[s]

    def example(self, i):
        w = self.ix.w
        s = int(w["sess"][i])
        mm = self.mmap(s)
        a = int(round(w["onset"][i] * SFREQ))
        x = np.asarray(mm[:, a:a + W], dtype=np.float32).copy()
        c = int(round((self.next_on[i] - w["onset"][i]) * SFREQ)) if np.isfinite(self.next_on[i]) else W
        c = max(c, 1)
        if c < W:
            need, fill = W - c, []
            pool = self.sil[s]
            while need > 0 and len(pool):
                g0, g1 = pool[self.rng.integers(len(pool))]
                L = min(need, int((g1 - g0) * SFREQ))
                b0 = int(round(g0 * SFREQ)) + self.rng.integers(0, max(1, int((g1 - g0) * SFREQ) - L + 1))
                fill.append(np.asarray(mm[:, b0:b0 + L], dtype=np.float32))
                need -= L
            if fill:
                x[:, c:] = np.concatenate(fill, 1)[:, :W - c]
        return dict(x=x, q=np.zeros(1, np.float32), y=np.array([w["label"][i]]), v50=np.array([w["v50"][i]]), subj=0)


def run(m, exs, bs=128):
    out = []
    with torch.no_grad():
        for k in range(0, len(exs), bs):
            b = collate(exs[k:k + bs])
            lg = m(b).float()
            out.append(torch.log_softmax(lg[b["qmask"]], -1)[:, :50].numpy())
    return np.concatenate(out)


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 35
    os.makedirs(OUT, exist_ok=True)
    mmd = os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mmd, f), mmap_mode="r").shape[1] for f in os.listdir(mmd) if f.endswith(".npy") and not f.startswith("sub-")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mmd)
    w = ix.w
    nsamp = ix.n_samples[w["sess"]]
    inwin = (w["onset"] * SFREQ + W) < nsamp
    rng = np.random.default_rng(int(os.environ.get("SEED", "0")))
    sp = Splicer(ix, rng)
    tr = np.nonzero((w["split"] == 0) & inwin)[0]
    va = np.nonzero((w["split"] == 1) & inwin & (w["v50"] >= 0))[0]
    print(f"local sessions {len(ns)}; train words {len(tr)}; val scored words {len(va)}; "
          f"val words with next onset inside 1 s: {np.mean(np.isfinite(sp.next_on[va]) & (sp.next_on[va] - w['onset'][va] < 1.0)):.2f}", flush=True)
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[x] for x in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    vex = [sp.example(i) for i in va]
    yv = w["v50"][va]
    raw = []
    for p in ([] if os.environ.get("SKIP_BASE") else OLD6):
        m, _ = load(p)
        raw.append(run(m, vex))
    for p, r in zip(OLD6, raw):
        print(f"  baseline {p.split('/')[-2]:14s} spliced-val macro top-10 {macro(lsm(r - lp), yv):.4f}", flush=True)
    if raw:
        E6 = lsm(np.mean([lsm(r - lp) for r in raw], 0))
        print(f"  baseline old6 ensemble {macro(E6, yv):.4f}", flush=True)
    else:
        raw, E6 = [np.zeros((len(yv), 50))], np.zeros((len(yv), 50))
    m, ck = load(INIT)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.05)
    t0, step = time.time(), 0
    while time.time() - t0 < minutes * 60:
        bi = rng.choice(tr, 64, replace=False)
        b = collate([sp.example(i) for i in bi])
        lg = m(b)
        loss = torch.nn.functional.cross_entropy(lg[b["qmask"]].float(), b["y"][b["qmask"]].clamp(min=0))
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 100 == 0:
            m.eval()
            r = run(m, vex)
            print(f"  step {step} ({time.time() - t0:.0f}s) loss {loss.item():.3f} expert spliced-val {macro(lsm(r - lp), yv):.4f} "
                  f"| old6+expert {macro(lsm(np.mean([lsm(x - lp) for x in raw + [r]], 0)), yv):.4f}", flush=True)
            torch.save({"model": m.state_dict(), "cfg": ck["cfg"]}, os.path.join(OUT, "expert.pt"))
            m.train()
    m.eval()
    r = run(m, vex)
    print(f"FINAL step {step}: expert {macro(lsm(r - lp), yv):.4f} | old6 {macro(E6, yv):.4f} | old6+expert "
          f"{macro(lsm(np.mean([lsm(x - lp) for x in raw + [r]], 0)), yv):.4f}", flush=True)
    torch.save({"model": m.state_dict(), "cfg": ck["cfg"]}, os.path.join(OUT, "expert.pt"))
    exs, _ = load_holdout(os.path.join(ROOT, "data/work/holdout"))
    iso = exs[-92:]
    H = run(m, iso)
    np.save(os.path.join(OUT, "holdout_iso_expert_logp50.npy"), H)
    S = lsm(H - lp)
    print(f"holdout isolated: distinct top-1 {len(np.unique(S.argmax(1)))}, words never in top-10 {50 - len(np.unique(np.argsort(-S, 1)[:, :10]))}")


if __name__ == "__main__":
    main()
