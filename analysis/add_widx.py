"""Add word indices (*_widx) to val_preds files written before widx was saved, by rebuilding the
deterministic val sets from the index (all sub-0 sessions assumed loaded except test sessions; no broad).
Alignment is only accepted if the rebuilt labels equal the stored labels position by position.
Usage: python analysis/add_widx.py <val_preds.npz> [...]   (writes <name>_widx.npz next to it)"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.data import Index, eval_units  # noqa: E402
import json  # noqa: E402


def main():
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    ns = {s["sid"]: (0 if s["part"] == "test" else 10 ** 9) for s in meta["sessions"]}
    ix = Index(os.path.join(ROOT, "data/index"), ns, os.path.join(ROOT, "data/work/mm"))
    sets = {}
    for mode in ("sentstart", "sentence", "word"):
        items = eval_units(ix, 1, mode)
        widx = np.concatenate([np.arange(sl.start, sl.stop) for _, _, _, sl in items])
        v = ix.w["v50"][widx]
        sets[f"val_{mode}"] = widx[v >= 0]
    for p in sys.argv[1:]:
        z = dict(np.load(p))
        for name, widx in sets.items():
            y = z.get(f"{name}_y")
            if y is None:
                continue
            ok = len(y) == len(widx) and (ix.w["v50"][widx] == y.astype(int)).all()
            print(f"{os.path.basename(p)} {name}: stored {len(y)}, rebuilt {len(widx)}, labels equal: {ok}")
            if ok:
                z[f"{name}_widx"] = widx
        out = p.replace(".npz", "_widx.npz")
        np.savez_compressed(out, **z)


if __name__ == "__main__":
    main()
