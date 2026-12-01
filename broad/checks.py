"""Known-answer checks for the pipeline (CPU, small).

1. metric: random logits -> BAcc@10 ~ 0.20; oracle logits -> 1.0
2. holdout: our example order / query onsets == pnpl's canonical LibriBrainCompetitionHoldout metadata
3. submission CSV: header and shape identical to pnpl.competition.write_submission
4. window cut: make_example on the memmap == (h5 window - median) / sigma at the same samples
5. A0 forward on a real batch
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, ROOT)
from lb.common import VOCAB50                                   # noqa: E402
from lb.data import load_holdout, make_example, robust_scale_params, collate  # noqa: E402
from lb.train import bacc_at_k, write_submission                  # noqa: E402


def check_metric():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 50, 20000)
    r, _ = bacc_at_k(rng.normal(size=(20000, 50)), y, 10)
    o = np.zeros((20000, 50))
    o[np.arange(20000), y] = 5
    p, _ = bacc_at_k(o, y, 10)
    print(f"1. metric random={r:.3f} (expect ~0.20) oracle={p:.3f} (expect 1.0)")
    assert abs(r - 0.2) < 0.02 and p == 1.0


def check_holdout():
    from pnpl.competition import LibriBrainCompetitionHoldout
    h = LibriBrainCompetitionHoldout(subjects=[0], data_path=ROOT + "data/work/holdout_pnpl", download=True)
    ours, n = load_holdout(ROOT + "data/work/holdout")
    flat = []
    for e in ours:
        flat += [float(t) for t in e["q"]]
    md = h.metadata
    assert len(md) == n == len(flat), (len(md), n, len(flat))
    src = ["sentence" if i < sum(1 for e in ours[:-92] for _ in e["q"]) else "word" for i in range(n)]
    on = np.array([m["onset_s"] for m in md])
    msrc = [m["source"] for m in md]
    assert msrc == src, "source order differs"
    err = np.abs(on - np.array(flat)).max()
    print(f"2. holdout rows {n}; source order matches pnpl; max onset diff vs pnpl {err:.2e} s")
    assert err < 1e-5
    # window content: pnpl window (raw) vs ours (scaled) must be an affine per-channel map of each other
    w0, m0 = h[5]
    e = ours[md[5]["epoch"]]
    st = int(round(e["q"][md[5]["word"]] * 250))
    mine = e["x"][:, st:st + 250]
    c = np.corrcoef(w0[0], mine[0])[0, 1]
    print(f"   row 5 window: corr(raw pnpl ch0, ours ch0) = {c:.4f} (expect ~1)")
    assert c > 0.999


def check_csv():
    from pnpl.competition import write_submission as pw
    p = np.full((960, 50), 0.02)
    write_submission("/tmp/claude-1000/ours.csv" if os.path.isdir("/tmp/claude-1000") else "ours.csv", p)
    ours_path = "/tmp/claude-1000/ours.csv" if os.path.isdir("/tmp/claude-1000") else "ours.csv"
    theirs = pw("/tmp/claude-1000/theirs.csv" if os.path.isdir("/tmp/claude-1000") else "theirs.csv",
                indices=np.arange(960), primary_probs=p, secondary_probs=p)
    a, b = open(ours_path).read().splitlines(), open(theirs).read().splitlines()
    print(f"3. csv header equal: {a[0] == b[0]}; rows {len(a)} vs {len(b)}; first row equal: {a[1] == b[1]}")
    assert a[0] == b[0] and len(a) == len(b) and a[1] == b[1]


def check_window():
    import h5py
    h5 = ROOT + "data/train/sub-0_ses-10_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
    mm = np.load(ROOT + "data/work/mm/Sherlock1_ses-10_run-1.npy", mmap_mode="r")
    with h5py.File(h5) as f:
        d = f["data"]
        med, sig = robust_scale_params(lambda a, b: d[:, a:b], d.shape[1])
        raw = d[:, 25000:25250]
    ex = make_example(mm, 100.0, 101.0, [100.0], [0], [0])
    ref = np.clip((raw - med[:, None]) / sig[:, None], -10, 10)
    err = np.abs(ex["x"] - ref).max()
    print(f"4. window cut matches h5 (fp16 tolerance): max abs err {err:.4f}, query at {ex['q'][0]:.3f}s")
    assert err < 0.02 and abs(ex["q"][0]) < 1e-6


def check_a0():
    import torch
    from lb.model import LinearWindow, ViT1D
    mm = np.load(ROOT + "data/work/mm/Sherlock1_ses-10_run-1.npy", mmap_mode="r")
    b = collate([make_example(mm, 100.0, 103.0, [100.0, 100.4, 101.1], [1, 2, 3], [1, 2, 3]),
                 make_example(mm, 200.0, 201.0, [200.0], [4], [4])])
    out = LinearWindow(2001)(b)
    out2 = ViT1D(2001, d=64, depth=1, heads=2)(b)
    print(f"5. A0 out {tuple(out.shape)}, A1 out {tuple(out2.shape)}, padded query rows {int((~b['qmask']).sum())}")
    assert out.shape == (2, 3, 2001) and out2.shape == (2, 3, 2001)


def check_loss():
    import json
    import torch
    import torch.nn.functional as F
    from lb.train import freq_weights, weighted_loss
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(6, 2001, generator=g, requires_grad=True)
    y = torch.tensor([1, 7, 49, 100, 2000, 60])
    v50 = torch.where(y < 50, y, torch.full_like(y, -1))
    ones = torch.ones(50)
    l0, _, _ = weighted_loss(lg, y, v50, 0.0, ones, 0.0)
    assert torch.allclose(l0, F.cross_entropy(lg, y))
    _, ce_v, ce51 = weighted_loss(lg, y, v50, 4.0, ones, 0.0)
    p = lg.softmax(-1)
    ref = torch.where(y < 50, -torch.log(p[torch.arange(6), y]), -torch.log(1 - p[:, :50].sum(1))).mean()
    assert torch.allclose(ce51, ref, atol=1e-5), (ce51, ref)
    loss, _, _ = weighted_loss(lg, y, v50, 4.0, ones, 0.0)
    loss.backward()
    assert lg.grad[3, 1] > 0
    # frequency weights on the real training counts: beta=1 -> equal total weight per class, mass preserved
    cnt = json.load(open(ROOT + "data/index/index.json"))["train_counts"]
    from lb.common import VOCAB50_NORM
    f = np.array([cnt[w] for w in VOCAB50_NORM], dtype=np.float64)
    w1 = freq_weights(f, 1.0)
    tot = f * w1
    assert np.allclose(tot, tot[0]) and np.isclose(tot.sum(), f.sum())
    assert np.allclose(freq_weights(f, 0.0), 1.0)
    # weights enter the loss: a 50-word example with weight 2 counts twice
    w = torch.ones(50); w[1] = 2.0
    a, _, _ = weighted_loss(lg[:1].detach(), y[:1], v50[:1], 0.0, w, 0.0)
    b, _, _ = weighted_loss(lg[:1].detach(), y[:1], v50[:1], 0.0, ones, 0.0)
    assert torch.allclose(a, 2 * b)
    print(f"6. loss: alpha=0 == CE; CE_51 closed form ok; penalises 50-mass on other targets; "
          f"beta=1 equalises class totals (freq ratio max/min {f.max()/f.min():.0f}x -> weights {w1.min():.3f}..{w1.max():.1f})")

def check_sampler():
    import itertools
    from lb.data import Index, TrainCrops
    ix = Index(ROOT + "data/index", {"Sherlock1_ses-10_run-1": np.load(ROOT + "data/work/mm/Sherlock1_ses-10_run-1.npy", mmap_mode="r").shape[1]},
               ROOT + "data/work/mm")
    w = ix.w
    units = np.nonzero(ix.unit_split == 0)[0]
    prefixes, runs = set(), set()
    for u in units:
        lab = tuple(w["label"][ix.unit_start[u]: ix.unit_start[u] + ix.unit_len[u]])
        for k in range(1, len(lab) + 1):
            prefixes.add(lab[:k])
        for i in range(len(lab)):
            for k in range(1, 10):
                if i + k <= len(lab):
                    runs.add(lab[i:i + k])
    n = 300
    st = list(itertools.islice(iter(TrainCrops(ix, mix=dict(start=1))), n))
    sg = list(itertools.islice(iter(TrainCrops(ix, mix=dict(single=1))), n))
    md = list(itertools.islice(iter(TrainCrops(ix, mix=dict(mid=1))), n))
    ok_start = np.mean([tuple(e["y"]) in prefixes for e in st])
    ok_single = np.mean([len(e["q"]) == 1 and e["x"].shape[1] == 250 for e in sg])
    ok_mid = np.mean([tuple(e["y"]) in runs for e in md])
    whole = np.mean([len(e["y"]) for e in st])
    print(f"7. sampler: start crops are unit prefixes {ok_start:.3f}; single crops 1 s/1 query {ok_single:.3f}; "
          f"mid crops are within-unit runs {ok_mid:.3f}; mean words per start crop {whole:.1f}")
    assert ok_start == 1.0 and ok_single == 1.0 and ok_mid == 1.0


if __name__ == "__main__":
    check_metric()
    check_loss()
    check_sampler()
    check_csv()
    check_window()
    check_a0()
    check_holdout()
    print("ALL CHECKS PASSED")
