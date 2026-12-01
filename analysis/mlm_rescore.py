"""Open-vocabulary context rescoring with a MASKED language model (natural sentences, most words outside the 50).

For every sentence row i, the context is the other words of its sentence/chunk: each neighbour j is our ensemble's
top-1 word (full 2001-way output) if that word is known (not <rare>) and its probability >= theta, else [MASK].
The target slot is [MASK]; one MLM forward gives log P(c | context) for each of the 50 competition words c
(first word-piece for multi-piece words). Final score for row i, word c:
    meg_i(c) + beta * (ctx_i(c) - U(c)),   U(c) = mean over rows of ctx(., c)   (frequency correction)
meg_i = our 50-way prior-corrected (tau 1) log-probs (validation: 6-model ensemble; holdout: the base CSV).
Validation: natural sentences of Sherlock1 ses-11 + TheMoth 29 (sentence-mode chunks, all words as rows), scored on
competition-word rows (macro top-10 among 50), with a paired bootstrap SD of the gain.
Usage: python analysis/mlm_rescore.py val
       python analysis/mlm_rescore.py holdout --csv base.csv --theta T --beta B --out out.csv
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
from lb.common import SFREQ, VOCAB50_NORM  # noqa: E402

MLM = os.environ.get("MLM_MODEL", "bert-large-uncased")
CACHE = os.path.join(ROOT, "analysis/cache/holdout_fullhead_ens6.npz")
SIDS = ["Sherlock1_ses-11_run-2", "TheMoth_ses-29_run-1"]


def lsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def val_groups():
    from lb.data import MAX_T, Index, eval_units
    mm = os.path.join(ROOT, "data/work/mm")
    ix = Index(os.path.join(ROOT, "data/index"), {s: np.load(os.path.join(mm, s + ".npy"), mmap_mode="r").shape[1]
                                                 for s in SIDS}, mm)
    ix.train_sess_allowed = None
    lens, corpus = [], []
    for sess, t0, t1, sl in eval_units(ix, 1, "sentence"):
        a = int(round(t0 * SFREQ))
        b = min(int(round(t1 * SFREQ)), a + MAX_T)
        q = ix.w["onset"][sl].astype(np.float32) - np.float32(a / SFREQ)
        k = int((q < (b - a) / SFREQ - 0.05).sum())
        lens.append(k)
        corpus.append(ix.sessions[int(sess)]["task"])
    return np.array(lens), np.array(corpus)


class Ctx:
    def __init__(self):
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        torch.set_num_threads(int(os.environ.get("MLM_THREADS", "10")))
        self.tok = AutoTokenizer.from_pretrained(MLM)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForMaskedLM.from_pretrained(MLM).to(self.dev).eval()
        self.mask = self.tok.mask_token
        words = ["it's" if w in ("it’s", "it's") else w for w in VOCAB50_NORM]
        self.cid = [self.tok(w, add_special_tokens=False)["input_ids"][0] for w in words]

    @torch.no_grad()
    def scores(self, sents, bs=64):
        """sents: list of (word list with None = mask, target index). Returns [n, 50] log P(word at target)."""
        out = np.zeros((len(sents), 50))
        for a in range(0, len(sents), bs):
            chunk = sents[a:a + bs]
            texts, tpos = [], []
            for words, t in chunk:
                toks = [self.tok.cls_token]
                for j, w in enumerate(words):
                    if j == t:
                        tpos.append(len(toks))
                        toks.append(self.mask)
                    elif w is None:
                        toks.append(self.mask)
                    else:
                        toks += self.tok.tokenize(w)
                toks.append(self.tok.sep_token)
                texts.append(self.tok.convert_tokens_to_ids(toks))
            L = max(map(len, texts))
            x = torch.zeros((len(texts), L), dtype=torch.long)
            m = torch.zeros((len(texts), L), dtype=torch.long)
            for r, t in enumerate(texts):
                x[r, :len(t)] = torch.tensor(t)
                m[r, :len(t)] = 1
            lg = self.model(input_ids=x.to(self.dev), attention_mask=m.to(self.dev)).logits
            lp = torch.log_softmax(lg[torch.arange(len(texts)), torch.tensor(tpos)].float(), -1)
            out[a:a + len(chunk)] = lp[:, self.cid].cpu().numpy()
        return out


def contexts(full, lens, theta, vocab):
    """For every row: its group's words (None = masked) and its position in the group."""
    top = full.argmax(1)
    conf = np.exp(full.max(1))
    words = [vocab[i] if (i < len(vocab) and conf[r] >= theta) else None for r, i in enumerate(top)]
    out, r0 = [], 0
    for n in lens:
        g = words[r0:r0 + n]
        for k in range(n):
            out.append((g, k))
        r0 += n
    return out


def sampled_ctx(ctx_model, full, lens, vocab, rows, S, k, seed=0):
    """Marginal context score: neighbours drawn from each row's top-k posterior (renormalised; <rare> -> [MASK]),
    S samples; returns log mean_s P_MLM(c | sample s) for the target rows `rows` (bool mask)."""
    rng = np.random.default_rng(seed)
    topk = np.argsort(-full, 1)[:, :k]
    pk = np.exp(np.take_along_axis(full, topk, 1))
    pk /= pk.sum(1, keepdims=True)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    grp = np.repeat(np.arange(len(lens)), lens)
    tgt = np.nonzero(rows)[0]
    acc = None
    for s in range(S):
        pick = np.array([topk[r, rng.choice(k, p=pk[r])] for r in range(len(full))])
        words = [vocab[i] if i < len(vocab) else None for i in pick]
        sents = []
        for r in tgt:
            g0, n = starts[grp[r]], lens[grp[r]]
            sents.append((words[g0:g0 + n], r - g0))
        C = ctx_model.scores(sents)
        acc = C if acc is None else np.logaddexp(acc, C)
    return acc - np.log(S)


def acc10(s, y):
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1) + 1
    return float(np.mean([(rank[y == c] <= 10).mean() for c in np.unique(y)]))


def run_val(a):
    z = np.load(CACHE)
    full, lab = z["val"], z["val_label"]
    meta = json.load(open(os.path.join(ROOT, "data/index/index.json")))
    vocab = meta["vocab"]
    lens, corpus_g = val_groups()
    assert lens.sum() == len(full), (lens.sum(), len(full))
    corpus = np.repeat(corpus_g, lens)
    cnt = meta["train_counts"]
    f = np.array([cnt[w] for w in VOCAB50_NORM], float) + 1
    meg = lsm(full[:, :50] - np.log(f / f.sum()))
    sc = lab < 50
    y = lab[sc]
    ctx_model = Ctx()
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, sc.sum(), sc.sum()) for _ in range(300)]
    print(f"val rows {len(full)} in {len(lens)} chunks; scored (competition) rows {sc.sum()}; "
          f"base macro top-10 {acc10(meg[sc], y):.3f}", flush=True)
    variants = [("theta", float(t)) for t in a.thetas.split(",") if t] + [("sampled", int(S)) for S in a.samples.split(",") if S]
    for kind, theta in variants:
        t0 = time.time()
        if kind == "sampled":
            C = sampled_ctx(ctx_model, full, lens, vocab, sc, theta, a.topk)
        else:
            C = ctx_model.scores([c for c, s in zip(contexts(full, lens, theta, vocab), sc) if s])
        U = C.mean(0)
        print(f"{kind} {theta}: ({time.time() - t0:.0f}s)", flush=True)
        for beta in [float(b) for b in a.betas.split(",")]:
            for db in (True, False):
                s = meg[sc] + beta * (C - (U if db else 0))
                g = [acc10(s[i], y[i]) - acc10(meg[sc][i], y[i]) for i in boots]
                per = " ".join(f"{c} {acc10(s[corpus[sc] == c], y[corpus[sc] == c]) - acc10(meg[sc][corpus[sc] == c], y[corpus[sc] == c]):+.3f}"
                               for c in np.unique(corpus))
                print(f"  beta {beta:5.2f} debias {db!s:5s}: top-10 {acc10(s, y):.3f}  gain {acc10(s, y) - acc10(meg[sc], y):+.3f}"
                      f" (sd {np.std(g):.3f})  [{per}]", flush=True)


def run_holdout(a):
    import pandas as pd
    from lb.train import write_submission
    z = np.load(CACHE)
    full = z["holdout"]
    vocab = json.load(open(os.path.join(ROOT, "data/index/index.json")))["vocab"]
    n_words = np.load(os.path.join(ROOT, "analysis/cache/holdout_nwords.npy"))
    lens = np.r_[n_words, np.ones(len(full) - n_words.sum(), int)]          # isolated rows: no context
    df = pd.read_csv(a.csv)
    P = df.iloc[:, 1:51].to_numpy(np.float64)
    meg = np.log(np.clip(P, 1e-300, None))
    meg -= np.logaddexp.reduce(meg, axis=1, keepdims=True)
    ctx_model = Ctx()
    C = ctx_model.scores(contexts(full, lens, a.theta, vocab))
    n_sent = int(n_words.sum())
    U = C[:n_sent].mean(0)
    s = meg.copy()
    s[:n_sent] = meg[:n_sent] + a.beta * (C[:n_sent] - U)
    Q = np.exp(s - s.max(1, keepdims=True))
    Q /= Q.sum(1, keepdims=True)
    write_submission(a.out, Q)
    ov = np.mean([len(set(p) & set(q)) for p, q in zip(np.argsort(-P, 1)[:n_sent, :10], np.argsort(-Q, 1)[:n_sent, :10])])
    print(f"wrote {a.out}: theta {a.theta}, beta {a.beta}; sentence-row top-10 overlap with input {ov:.2f}/10")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "holdout"])
    ap.add_argument("--thetas", default="0.0,0.3,0.6")
    ap.add_argument("--samples", default="", help="comma list of S for sampled (marginalised) context, e.g. 8")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--betas", default="0.1,0.2,0.3,0.5,0.75,1.0")
    ap.add_argument("--csv")
    ap.add_argument("--theta", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--out")
    a = ap.parse_args()
    run_val(a) if a.mode == "val" else run_holdout(a)


if __name__ == "__main__":
    main()
