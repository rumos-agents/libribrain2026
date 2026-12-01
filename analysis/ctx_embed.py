"""Contextual language-model embeddings for every word of the index (targets for the emb_aux training loss).

1. words: rebuild the index from the events into a temp dir (lb.build_index.build, which now also writes words.npy)
   and verify that its arrays equal the existing index.npz row by row; then use its words.npy.
2. For every unit (sentence), BERT-base-uncased hidden states of layer LAYER; a word's vector = mean of its
   sub-word vectors (units longer than 256 tokens: words beyond the cut get a zero row = ignored by the loss).
3. PCA to DIM dimensions (fitted on a sample of train-split words), saved as float16 [n_rows, DIM].
Usage: python analysis/ctx_embed.py <events_dir> <index_dir> <out.npy>
"""
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb import build_index  # noqa: E402

LAYER, DIM, MODEL = 8, 256, "bert-base-uncased"


def main():
    events_dir, index_dir, out = sys.argv[1:4]
    tmp = tempfile.mkdtemp()
    build_index.build(events_dir, tmp)
    a, b = np.load(os.path.join(tmp, "index.npz")), np.load(os.path.join(index_dir, "index.npz"))
    for k in ("sess", "onset", "unit", "label", "split"):
        assert a[k].shape == b[k].shape and (a[k] == b[k]).all(), f"rebuilt index differs in {k}"
    words = np.load(os.path.join(tmp, "words.npy"))
    shutil.copy(os.path.join(tmp, "words.npy"), os.path.join(index_dir, "words.npy"))
    print(f"index verified ({len(words)} rows); words.npy -> {index_dir}", flush=True)
    from transformers import AutoModel, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, output_hidden_states=True).to(dev).eval()
    unit = b["unit"]
    starts = np.r_[0, np.nonzero(unit[1:] != unit[:-1])[0] + 1]
    ends = np.r_[starts[1:], len(unit)]
    E = np.zeros((len(words), 768), np.float32)
    bs = 64
    with torch.no_grad():
        for i in range(0, len(starts), bs):
            chunk = list(zip(starts[i:i + bs], ends[i:i + bs]))
            sents = [[str(w) for w in words[s:e]] for s, e in chunk]
            enc = tok(sents, is_split_into_words=True, truncation=True, max_length=256, padding=True, return_tensors="pt")
            hs = model(**{k: v.to(dev) for k, v in enc.items()}).hidden_states[LAYER].float().cpu().numpy()
            for j, (s, e) in enumerate(chunk):
                wid = enc.word_ids(j)
                acc = {}
                for t, w in enumerate(wid):
                    if w is not None:
                        acc.setdefault(w, []).append(t)
                for w, ts in acc.items():
                    E[s + w] = hs[j, ts].mean(0)
            if i % (bs * 200) == 0:
                print(f"  units {i}/{len(starts)}", flush=True)
    rng = np.random.default_rng(0)
    tr = np.nonzero((b["split"] == 0) & (np.abs(E).sum(1) > 0))[0]
    S = E[rng.choice(tr, min(200000, len(tr)), replace=False)]
    mu = S.mean(0)
    _, _, vt = np.linalg.svd(S - mu, full_matrices=False)
    P = vt[:DIM].T
    ok = np.abs(E).sum(1) > 0
    Z = np.zeros((len(E), DIM), np.float32)
    Z[ok] = (E[ok] - mu) @ P
    np.save(out, Z.astype(np.float16))
    print(f"wrote {out}: {Z.shape}, rows with embedding {ok.mean():.4f}")


if __name__ == "__main__":
    main()
