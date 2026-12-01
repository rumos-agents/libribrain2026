"""How well can MEG tell speech from silence? Uses a phoneme model's frame head (class 0 = no phoneme) as a pause
detector on natural validation sentences (Sherlock1 ses-11 + TheMoth 29, holdout-style crops).

Frame level: AUC of P(none) for silent vs speech tokens (token = 32 ms, label at the token centre).
Word level (consecutive words in a crop): predicted silence fraction between a word's onset and the next onset
(mean P(none) over those tokens) vs the true pause = next onset - (onset + duration):
  correlation with the true silence fraction, AUC for "pause >= 0.1 s", and the same split by gap length.
Usage: python analysis/pause_detector.py <phoneme ckpt>
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import SFREQ  # noqa: E402
from lb.data import EvalSet, Index, collate, eval_units  # noqa: E402
from lb.model import build_model  # noqa: E402
from lb.phonemes import PhonemeTable  # noqa: E402

SIDS = ["Sherlock1_ses-11_run-2", "TheMoth_ses-29_run-1"]


def auc(score, pos):
    pos = np.asarray(pos, bool)
    r = np.argsort(np.argsort(score)) + 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main():
    mm = os.path.join(ROOT, "data/work/mm")
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1]
                                                 for s in SIDS}, mm)
    ix.train_sess_allowed = None
    ph = PhonemeTable(os.path.join(ROOT, "data/index"))
    items = eval_units(ix, 1, "sentence")
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    sd = ck["model"]
    torch.manual_seed(0)
    m = build_model(ck["cfg"], sd["head.weight"].shape[0])
    m.ph_head = torch.nn.Linear(m.head.in_features, sd["ph_head.weight"].shape[0])
    m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("emb_head.", "dur_head."))})
    m.eval()
    torch.set_num_threads(10)
    ds = EvalSet(ix, items)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, collate_fn=collate)
    st = m.stride
    fr_p, fr_lab = [], []
    wp, wtrue, wgap = [], [], []
    k = 0
    w = ix.w
    with torch.no_grad():
        for b in dl:
            m(b)
            pn = torch.softmax(m.ph_head(m.norm(m._z_patches)).float(), -1)[..., 0].numpy()   # P(no phoneme)
            for j in range(len(pn)):
                sess, t0, t1, sl = items[k]
                k += 1
                a = int(round(t0 * SFREQ))
                T = int(b["xmask"][j].sum())
                lab = ph.frames(int(sess), a, a + T)[st // 2::st]
                n = min(len(lab), pn.shape[1])
                fr_p.append(pn[j, :n])
                fr_lab.append(lab[:n] == 0)
                on = w["onset"][sl] - a / SFREQ
                du = w["dur"][sl]
                for i in range(len(on) - 1):                      # consecutive words inside the crop
                    t_a, t_b = int(on[i] * SFREQ / st), int(on[i + 1] * SFREQ / st)
                    if t_b <= t_a or t_b > n:
                        continue
                    gap = on[i + 1] - on[i]
                    pause = max(0.0, gap - du[i])
                    wp.append(pn[j, t_a:t_b].mean())
                    wtrue.append(pause / gap)
                    wgap.append(gap)
    fp, fl = np.concatenate(fr_p), np.concatenate(fr_lab)
    wp, wtrue, wgap = map(np.array, (wp, wtrue, wgap))
    pause = wtrue * wgap
    print(f"frames {len(fp)} (silent {fl.mean():.2f}): AUC P(none) silent-vs-speech {auc(fp, fl):.3f}")
    print(f"word gaps {len(wp)}: corr(pred silence fraction, true) {np.corrcoef(wp, wtrue)[0, 1]:.3f}; "
          f"AUC pause>=0.1s {auc(wp, pause >= 0.1):.3f} (share {np.mean(pause >= 0.1):.2f}); "
          f"AUC pause>=0.05s {auc(wp, pause >= 0.05):.3f}")
    for lo, hi in ((0, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 10)):
        mk = (wgap >= lo) & (wgap < hi)
        print(f"  gap {lo}-{hi}s: n {mk.sum():5d}, true pause>=0.1s {np.mean(pause[mk] >= 0.1):.2f}, "
              f"AUC {auc(wp[mk], pause[mk] >= 0.1):.3f}, corr {np.corrcoef(wp[mk], wtrue[mk])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
