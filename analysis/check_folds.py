"""Known-answer check for lb.folds.apply: no training crop may overlap a moved (fold) unit.

Builds the Index from the local/server memmaps, applies fold F, then samples many crops from random TRAIN units with
TrainCrops._crop, recording every (session, t0, t1) that passes the zone test. Fold-unit spans are computed directly
from the word arrays (first onset .. last offset), independently of the zones. Also checks that the fold units are
validation units and that no fold word remains in a training unit.
Usage: python analysis/check_folds.py <fold> [n_crops]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb import folds  # noqa: E402
from lb.data import Index, TrainCrops  # noqa: E402


def main():
    fold = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    mm = os.path.join(ROOT, "work/mm") if os.path.isdir(os.path.join(ROOT, "work/mm")) else os.path.join(ROOT, "data/work/mm")
    ns = {f[:-4]: np.load(os.path.join(mm, f), mmap_mode="r").shape[1] for f in os.listdir(mm) if f.endswith(".npy")}
    ix = Index(os.path.join(ROOT, "data/index"), ns, mm)
    units = folds.apply(ix, os.path.join(ROOT, "data/index/folds_top200.npz"), fold)
    w = ix.w
    fu = np.nonzero(np.isin(w["unit"][ix.unit_start], list(units)))[0]
    assert (ix.unit_split[fu] == 1).all(), "fold units must be validation units"
    assert not np.isin(w["unit"][ix.unit_start[ix.unit_split == 0]], list(units)).any(), "fold unit left in training"
    spans = {}
    for u in fu:
        st, ln, s = ix.unit_start[u], ix.unit_len[u], int(ix.unit_sess[u])
        spans.setdefault(s, []).append((w["onset"][st], w["onset"][st + ln - 1] + w["dur"][st + ln - 1]))
    spans = {s: np.array(v) for s, v in spans.items()}
    calls = []
    orig = ix.in_zone

    def spy(sess, a, b):
        r = orig(sess, a, b)
        if not r:
            calls.append((int(sess), a, b))
        return r

    ix.in_zone = spy
    ds = TrainCrops(ix, seed=0, mix=dict(single=0.2, start=0.3, mid=0.2, long=0.3))
    rng = np.random.default_rng(0)
    tr = np.nonzero(ix.unit_split == 0)[0]
    # bias the draw towards sessions that contain fold units (where a leak could happen)
    near = tr[np.isin(ix.unit_sess[tr], list(spans))]
    cache = {}
    for _ in range(n):
        u = int(rng.choice(near))
        s = int(ix.unit_sess[u])
        if s not in cache:                                # crop POSITIONS only: zero-stride stand-in, no disk reads
            cache = {s: np.lib.stride_tricks.as_strided(np.zeros(1, np.float16), shape=(306, int(ix.n_samples[s])),
                                                        strides=(0, 0))}
        ds._crop(rng, u, cache[s])
    bad = 0
    for s, a, b in calls:
        z = spans.get(s)
        if z is not None and np.any((z[:, 0] < b) & (z[:, 1] > a)):
            bad += 1
    print(f"fold {fold}: {len(fu)} fold units validation-only; {len(calls)} crops passed the zone test "
          f"({n} draws from train units in sessions with fold units); overlapping a fold unit: {bad}")
    assert bad == 0
    print("FOLD CHECK PASSED")


if __name__ == "__main__":
    main()
