"""Language-model rescoring of SENTENCE rows (holdout sentences appear to consist only of the 50 vocabulary words).

For each sentence (n words, per-position MEG log-probs over the 50 words):
  1. beam search over word sequences, score = sum_i meg_i(w_i) + beta * log p_LM(sentence)   (prefix LM scores
     during the search, full sentence with final period at the end);
  2. for the top-K final hypotheses (posterior pi_k ~ exp(score_k)), every position i and every word w:
     L_k(i, w) = log p_LM(hypothesis k with w at position i);
     new score(i, w) = meg_i(w) + beta * logsumexp_k(log pi_k + L_k(i, w))  -> full ranking of all 50 words.
Isolated rows are left unchanged.

Modes:
  proxy  : known-direction check. Runs of 3-8 consecutive in-vocabulary words from the training transcripts get, for
           each word, a REAL validation prediction row of our model for that same word (sentence mode, tau 1).
           Reports macro top-10 before/after for several beta values.
  holdout: rescore a submission CSV's sentence rows; writes a new CSV.
Usage:
  python analysis/lm_rescore.py proxy --preds kaggle_runs/full2-k1/plain/val_preds_best.npz --n 300
  python analysis/lm_rescore.py holdout --csv submissions/X.csv --beta 0.5 --out submissions/Y.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lb.common import VOCAB50, VOCAB50_NORM  # noqa: E402

MODEL = os.environ.get("LM_MODEL", "Qwen/Qwen2.5-0.5B")
N_SENT_ROWS = 868


class LM:
    def __init__(self, name=MODEL):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(int(os.environ.get("LM_THREADS", "10")))
        self.tok = AutoTokenizer.from_pretrained(name)
        self.dev = torch.device(os.environ.get("LM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
        dt = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(self.dev).eval()
        self.prefix = self.tok("\n", add_special_tokens=False)["input_ids"]
        self.cache = {}

    @staticmethod
    def text(words, final):
        ws = ["I" if w == "i" else ("it's" if w in ("it’s", "it's") else w) for w in words]
        s = " ".join(ws)
        s = s[:1].upper() + s[1:]
        return s + ("." if final else "")

    @torch.no_grad()
    def score(self, seqs, final=True, bs=int(os.environ.get("LM_BS", "256"))):
        """Total log-prob of each word sequence (list of lists of vocab words)."""
        texts = [self.text(s, final) for s in seqs]
        out = np.empty(len(texts))
        todo = [i for i, t in enumerate(texts) if t not in self.cache]
        for a in range(0, len(todo), bs):
            idx = todo[a:a + bs]
            ids = [self.prefix + self.tok(texts[i], add_special_tokens=False)["input_ids"] for i in idx]
            L = max(map(len, ids))
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
            x = torch.full((len(ids), L), pad, dtype=torch.long)
            m = torch.zeros((len(ids), L), dtype=torch.long)
            for r, t in enumerate(ids):
                x[r, :len(t)] = torch.tensor(t)
                m[r, :len(t)] = 1
            x, m = x.to(self.dev), m.to(self.dev)
            lp = torch.log_softmax(self.model(input_ids=x, attention_mask=m).logits.float(), -1)
            tgt = x[:, 1:]
            g = lp[:, :-1].gather(2, tgt[..., None])[..., 0] * m[:, 1:]
            g[:, :len(self.prefix) - 1] = 0                      # score only the sentence tokens
            for r, i in enumerate(idx):
                self.cache[texts[i]] = float(g[r].sum().cpu())
        for i, t in enumerate(texts):
            out[i] = self.cache[t]
        return out


def rescore_sentence(lm, meg, beta, B=16, K=12, top=5):
    """meg: [n, 50] log-probs. Returns the LM context term ctx [n, 50] (log-prob of the sentence with w at
    position i, mixed over the top hypotheses); the caller combines meg + beta * (ctx - U) with U a per-word
    frequency term (debiasing) or U = 0."""
    n = len(meg)
    beams = [((), 0.0)]                                          # (word ids, meg score)
    for i in range(n):
        cand = np.argsort(-meg[i])[:K]
        ext = [(b + (int(c),), s + meg[i, c]) for b, s in beams for c in cand]
        lmv = lm.score([[VOCAB50_NORM[j] for j in b] for b, _ in ext], final=(i == n - 1))
        tot = np.array([s for _, s in ext]) + beta * lmv
        keep = np.argsort(-tot)[:B]
        beams = [ext[j] for j in keep]
        last_tot = tot[keep]
    k = min(top, len(beams))
    logpi = last_tot[:k] - np.logaddexp.reduce(last_tot[:k])
    ctx = np.empty_like(meg)
    for i in range(n):
        seqs, owner = [], []
        for kk in range(k):
            base = list(beams[kk][0])
            for w in range(50):
                s = base.copy()
                s[i] = w
                seqs.append([VOCAB50_NORM[j] for j in s])
                owner.append(kk)
        L = lm.score(seqs, final=True).reshape(k, 50)
        ctx[i] = np.logaddexp.reduce(logpi[:, None] + L, axis=0)
    return ctx


def combine(megs, ctxs, beta, debias):
    """megs, ctxs: lists of [n_i, 50]. U(w) = mean over all positions of ctx(., w) (removes the LM's word-frequency
    preference, keeps context-specific deviations)."""
    C = np.concatenate(ctxs)
    C = C - C.mean(1, keepdims=True)                             # per-position constant does not change ranking
    U = C.mean(0) if debias else np.zeros(50)
    return np.concatenate(megs) + beta * (C - U)


def acc10(s, y):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in np.unique(y)]))


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def proxy(a):
    z = np.load(os.path.join(ROOT, "data/index/index.npz"))
    v50, unit = z["v50"], z["unit"]
    runs, cur = [], []
    for i in range(len(v50)):
        if v50[i] >= 0 and (not cur or unit[i] == unit[cur[-1]]):
            cur.append(i)
        else:
            if 3 <= len(cur) <= 8:
                runs.append(cur)
            cur = [i] if v50[i] >= 0 else []
    rng = np.random.default_rng(0)
    runs = [runs[i] for i in rng.choice(len(runs), min(a.n, len(runs)), replace=False)]
    cnt = json.load(open(os.path.join(ROOT, "data/index/index.json")))["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    lp = np.log(f / f.sum())
    # one or more val_preds files (comma list): average of per-model log-softmax (tau 1) on the shared tokens,
    # aligned by val_sentence_widx (same kernel index numbering, checked by labels)
    files = [np.load(q, allow_pickle=True) for q in a.preds.split(",")]
    common = set(files[0]["val_sentence_widx"].tolist())
    for q in files[1:]:
        common &= set(q["val_sentence_widx"].tolist())
    common = np.array(sorted(common))
    acc_rows, yv = [], None
    for q in files:
        pos = {w: i for i, w in enumerate(q["val_sentence_widx"])}
        ii = np.array([pos[w] for w in common])
        yy = q["val_sentence_y"][ii]
        assert yv is None or (yy == yv).all()
        yv = yy
        acc_rows.append(lsm(q["val_sentence_logits"][ii].astype(np.float64) - lp))
    rows = lsm(np.mean(acc_rows, 0))
    print(f"proxy rows: mean of {len(files)} model(s) on {len(common)} shared val tokens", flush=True)
    by = {c: np.nonzero(yv == c)[0] for c in range(50)}
    sents = []
    for r in runs:
        ys = v50[r]
        if any(len(by[c]) == 0 for c in ys):
            continue
        sents.append((ys, np.stack([rows[rng.choice(by[c])] for c in ys])))
    print(f"proxy: {len(sents)} in-vocab runs (3-8 words) from transcripts; e.g. "
          + " | ".join(" ".join(VOCAB50_NORM[c] for c in s[0]) for s in sents[:4]), flush=True)
    if a.dump:
        np.savez_compressed(a.dump, y=np.concatenate([s[0] for s in sents]), rows=np.concatenate([s[1] for s in sents]),
                            lens=np.array([len(s[0]) for s in sents]))
        print(f"dumped proxy inputs -> {a.dump}")
        return
    proxy_eval(sents, a)


def proxy_file(a):
    z = np.load(a.proxy_npz)
    cut = np.r_[0, np.cumsum(z["lens"])]
    sents = [(z["y"][cut[i]:cut[i + 1]], z["rows"][cut[i]:cut[i + 1]]) for i in range(len(z["lens"]))]
    print(f"proxy from {a.proxy_npz}: {len(sents)} runs, {cut[-1]} words", flush=True)
    proxy_eval(sents, a)


def proxy_eval(sents, a):
    lm = LM()
    y = np.concatenate([s[0] for s in sents])
    base = np.concatenate([s[1] for s in sents])
    print(f"  MEG only: macro top-10 {acc10(base, y):.3f} (n words {len(y)})", flush=True)
    for beta in [float(b) for b in a.betas.split(",")]:
        t = time.time()
        ctxs = [rescore_sentence(lm, s[1], beta) for s in sents]
        for db in (False, True):
            new = combine([s[1] for s in sents], ctxs, beta, db)
            print(f"  beta {beta} debias {db}: macro top-10 {acc10(new, y):.3f}  ({time.time() - t:.0f}s)", flush=True)


def valfile(a):
    """Exact holdout method on NATURAL validation sentences: npz with logp [n, 50] (all rows), lens (chunk sizes),
    label (v50 id or -1). Every position is forced into the 50 words (as on the holdout); only rows with
    label >= 0 are scored (macro top-10). Reports base vs rescored for each beta (debias on)."""
    z = np.load(a.valnpz)
    logp, lens, lab = z["logp"], z["lens"], z["label"]
    lm = LM()
    sc = lab >= 0
    y = lab[sc]
    print(f"natural val: {len(lens)} chunks, {len(lab)} rows, scored {sc.sum()}; base macro top-10 {acc10(logp[sc], y):.3f}", flush=True)
    for beta in [float(b) for b in a.betas.split(",")]:
        t, r0, ctxs, megs = time.time(), 0, [], []
        for n in lens:
            megs.append(logp[r0:r0 + n])
            ctxs.append(rescore_sentence(lm, logp[r0:r0 + n], beta, B=a.beam, K=a.cand, top=a.top))
            r0 += n
        new = combine(megs, ctxs, beta, True)
        rng = np.random.default_rng(0)
        g = []
        for _ in range(300):
            i = rng.integers(0, sc.sum(), sc.sum())
            g.append(acc10(new[sc][i], y[i]) - acc10(logp[sc][i], y[i]))
        print(f"  beta {beta}: rescored {acc10(new[sc], y):.3f}  gain {acc10(new[sc], y) - acc10(logp[sc], y):+.3f} "
              f"(sd {np.std(g):.3f})  ({time.time() - t:.0f}s)", flush=True)


def holdout(a):
    import pandas as pd
    df = pd.read_csv(a.csv)
    cols = list(df.columns[1:51])
    assert [c for c in cols] == list(VOCAB50), "column order must be VOCAB50"
    P = df[cols].to_numpy(np.float64)
    logp = np.log(np.clip(P, 1e-300, None))
    logp = logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)
    if a.nwords:
        n_words = np.load(a.nwords)
    else:
        n_words = np.load(os.path.join(ROOT, "data/work/holdout/subj00_holdout01_sentence.npz"))["word_mask"].sum(1)
    assert n_words.sum() == N_SENT_ROWS
    lm = LM()
    out = logp.copy()
    r0, t, ctxs, megs = 0, time.time(), [], []
    for k, n in enumerate(n_words):
        megs.append(logp[r0:r0 + n])
        ctxs.append(rescore_sentence(lm, logp[r0:r0 + n], a.beta, B=a.beam, K=a.cand, top=a.top))
        r0 += n
        if k % 20 == 0:
            print(f"  sentence {k}/{len(n_words)} ({time.time() - t:.0f}s)", flush=True)
    out[:N_SENT_ROWS] = combine(megs, ctxs, a.beta, a.debias)
    Q = np.exp(out - out.max(1, keepdims=True))
    Q /= Q.sum(1, keepdims=True)
    from lb.train import write_submission
    write_submission(a.out, Q)
    top1 = [" ".join(VOCAB50_NORM[j] for j in out[r:r + n].argmax(1)) for r, n in
            zip(np.r_[0, np.cumsum(n_words)[:-1]][:8], n_words[:8])]
    print(f"wrote {a.out}; first argmax sentences: " + " | ".join(top1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["proxy", "proxyfile", "holdout", "valfile"])
    ap.add_argument("--valnpz", default="")
    ap.add_argument("--dump", default="")
    ap.add_argument("--proxy-npz", default="")
    ap.add_argument("--preds", default="kaggle_runs/full2-k1/plain/val_preds_best.npz")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--betas", default="0.25,0.5,1.0")
    ap.add_argument("--csv")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--out")
    ap.add_argument("--debias", type=int, default=1)
    ap.add_argument("--nwords", default="", help="npy with words per holdout sentence (instead of the holdout npz)")
    ap.add_argument("--beam", type=int, default=16, help="hypotheses kept per position")
    ap.add_argument("--cand", type=int, default=12, help="candidate words per position (50 = all)")
    ap.add_argument("--top", type=int, default=5, help="final hypotheses used for per-position re-ranking")
    a = ap.parse_args()
    {"proxy": proxy, "proxyfile": proxy_file, "holdout": holdout, "valfile": valfile}[a.mode](a)


if __name__ == "__main__":
    main()
