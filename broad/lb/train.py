"""Train / evaluate / predict holdout. Writes metrics.jsonl, best.pt, submission_deep.csv to out_dir.

One head over the training vocabulary V (50 competition words first, in submission order, then the
top training words, then <rare>). Loss, with p = softmax over all V:
    L = CE_V(p, y)                       every word (label smoothing)
      + alpha * CE_51(p, y51)            50 words + one "other" bucket, log p_other = logsumexp(log p[50:])
  For a competition-word target, CE_51 = -log p(word): misses on the 50 cost (1 + alpha)x.
  For any other target, CE_51 = -log(1 - sum_50 p): probability put on the 50 is penalised directly.
  Frequency weights (both terms): an example whose target is competition word c gets weight
  freq_c^-beta, rescaled so the 50-word targets keep their total weight; all other examples weight 1.
  beta = 1 gives each of the 50 words equal total weight (in-loss equivalent of subtracting log prior).
Head "51" (cfg head="51"): the model outputs only the 50 words + "other"; loss = weighted CE_51.
Control (cfg zero_meg=true): MEG input replaced by zeros in training and evaluation, onsets kept ->
measures how much is decodable from word timing alone.
Scored: raw logits of the 50 (renormalised among them). tau-adjusted variants (logits - tau * log
train prior) are logged as calibration diagnostics only; select_tau is fixed in advance (default 0).
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import MOSES50, VOCAB50
from .data import EvalSet, TrainCrops, collate, eval_units, load_holdout
from .model import build_model

TAUS = (0.0, 0.5, 1.0)


SCORE = slice(0, 50)


def freq_weights(freq50, beta):
    """Per-class weights for the 50 words: freq^-beta, rescaled so sum(freq * w) == sum(freq)."""
    w = freq50 ** (-beta)
    return w * freq50.sum() / (freq50 * w).sum()


def weighted_loss(logits, y, v50, alpha, w50, label_smoothing):
    """logits: N,V (already masked to real queries); y: N full-vocab targets; v50: N (-1 if not in 50);
    w50: 50 per-class weights (applied to examples whose target is one of the 50, in both terms)."""
    sw = torch.where(v50 >= 0, w50[v50.clamp(min=0)], torch.ones_like(v50, dtype=w50.dtype))
    t51 = torch.where(v50 >= 0, v50, torch.full_like(v50, 50))
    if logits.shape[1] == 51:            # 50 + other head: weighted CE_51 only
        ce51 = (sw * F.cross_entropy(logits, t51, label_smoothing=label_smoothing, reduction="none")).mean()
        return ce51, torch.zeros((), device=logits.device), ce51.detach()
    ce_v = (sw * F.cross_entropy(logits, y, label_smoothing=label_smoothing, reduction="none")).mean()
    if alpha == 0:
        return ce_v, ce_v.detach(), torch.zeros((), device=logits.device)
    logp = F.log_softmax(logits, -1)
    lp51 = torch.cat([logp[:, :50], torch.logsumexp(logp[:, 50:], -1, keepdim=True)], 1)
    ce51 = (sw * F.nll_loss(lp51, t51, reduction="none")).mean()
    return ce_v + alpha * ce51, ce_v.detach(), ce51.detach()


def bacc_at_k(logits, y, k):
    top = np.argsort(-logits, axis=1)[:, :k]
    hit = (top == y[:, None]).any(1)
    cls = np.unique(y)
    return float(np.mean([hit[y == c].mean() for c in cls])), len(cls)


def corpus_of(task):
    return "Sherlock" if task.startswith("Sherlock") else task


@torch.no_grad()
def predict(model, loader, device, amp, sl=SCORE, zero_meg=False, loss_fn=None, dtype=torch.float16):
    """Returns (scored logits, v50 labels[, mean loss]) for all real queries, in loader order."""
    model.eval()
    out_l, out_y, out_ex = [], [], []
    loss_sum, loss_n = 0.0, 0
    for bi, b in enumerate(loader):
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        if zero_meg:
            b["x"] = torch.zeros_like(b["x"])
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            full = model(b).float()
        lg = full[..., sl]
        m = b["qmask"]
        if loss_fn is not None:
            mm = m & (b["y"] >= 0)
            if mm.any():
                loss_sum += float(loss_fn(full[mm], b["y"][mm], b["v50"][mm])) * int(mm.sum())
                loss_n += int(mm.sum())
        out_l.append(lg[m].cpu().numpy())
        out_y.append(b["v50"][m].cpu().numpy())
    model.train()
    if loss_fn is not None:
        return np.concatenate(out_l), np.concatenate(out_y), loss_sum / max(1, loss_n)
    return np.concatenate(out_l), np.concatenate(out_y)


def evaluate(model, index, sets, device, amp, log_prior50, sl, zero_meg=False, loss_fn=None, dtype=torch.float16):
    res = {}
    for name, (items, loader) in sets.items():
        lg, y, vloss = predict(model, loader, device, amp, sl, zero_meg, loss_fn, dtype)
        res[f"{name}/loss"] = vloss
        corp = np.concatenate([np.full(ws.stop - ws.start, corpus_of(index.sessions[s]["task"]), dtype=object)
                               for s, _, _, ws in items])
        if len(corp) != len(y):          # queries dropped by the crop cap: fall back to pooled only
            corp = np.full(len(y), "all", dtype=object)
        keep = y >= 0
        lg, y, corp = lg[keep], y[keep], corp[keep]
        for tau in TAUS:
            adj = lg - tau * log_prior50
            res[f"{name}/tau{tau}/bacc10"], ncls = bacc_at_k(adj, y, 10)
            res[f"{name}/tau{tau}/bacc1"], _ = bacc_at_k(adj, y, 1)
            for c in sorted(set(corp)):
                mk = corp == c
                if mk.sum() >= 50:
                    res[f"{name}/tau{tau}/{c}/bacc10"], _ = bacc_at_k(adj[mk], y[mk], 10)
        res[f"{name}/n"] = int(len(y))
        res[f"{name}/classes"] = int(ncls)
    return res


def write_submission(path, probs):
    n = len(probs)
    with open(path, "w") as f:
        f.write(",".join(["index"] + VOCAB50 + ["moses_" + w for w in MOSES50]) + "\n")
        uni = ",".join(["0.020000"] * 50)
        for i in range(n):
            f.write(f"{i}," + ",".join(f"{p:.6f}" for p in probs[i]) + "," + uni + "\n")


def run(cfg, index, out_dir, device, log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))
    amp = device.type == "cuda"
    bf16 = amp and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    V = len(index.vocab)
    head = cfg.get("head", "full")
    assert head in ("full", "51")
    model = build_model(cfg, V if head == "full" else 51).to(device)
    zero_meg = bool(cfg.get("zero_meg", False))
    sl = SCORE
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model {cfg['arch']} params {n_params/1e6:.2f}M, head {head} ({V if head == 'full' else 51} outputs), zero_meg {zero_meg}")
    if cfg.get("subject_embed", "none") != "none" or (index.sess_subj[index.n_samples > 0] != 0).any():
        log(f"subjects: subject_embed {cfg.get('subject_embed', 'none')}, broad_weight {cfg.get('broad_weight')} "
            f"(None = proportional to train units)")
    log_prior50 = np.log(index.label_prior[:50] / index.label_prior[:50].sum())
    alpha, beta = float(cfg.get("alpha", 4.0)), float(cfg.get("beta", 0.0))
    select_tau = float(cfg.get("select_tau", 0.0))      # fixed in advance; never a max over taus
    assert select_tau in TAUS
    w50_np = freq_weights(index.label_prior[:50].astype(np.float64), beta)
    w50 = torch.tensor(w50_np, dtype=torch.float32, device=device)
    log(f"loss: CE_V + {alpha} * CE_51, freq-weight beta {beta} (w50 min {w50_np.min():.3f} max {w50_np.max():.2f}), "
        f"select_tau {select_tau}")

    bs = cfg["batch_size"]
    nw = cfg["workers"] if cfg.get("workers") is not None else max(1, (os.cpu_count() or 4) - 1)
    n_train_words = int((index.w["split"] == 0).sum())
    log(f"precision {'bf16' if bf16 else ('fp16+scaler' if amp else 'fp32')}, workers {nw}, train words {n_train_words}, "
        f"sampling {cfg.get('mix') or 'default'}")
    train_dl = torch.utils.data.DataLoader(TrainCrops(index, mix=cfg.get("mix"), seed=cfg.get("seed", 0)),
                                           batch_size=bs, collate_fn=collate, num_workers=nw, pin_memory=amp,
                                           persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
    train_dl.dataset.broad_weight = cfg.get("broad_weight")      # lb/broad.py; set before workers start
    sets = {}
    for split_name, split in (("val", 1), ("trainsub", 0)):
        for mode in ("sentence", "word"):
            mu = cfg.get("eval_max_units") if split == 1 else cfg.get("trainsub_units", 300)
            items = eval_units(index, split, mode, max_units=mu, seed=1)
            if not items:
                continue
            dl = torch.utils.data.DataLoader(EvalSet(index, items), batch_size=bs, collate_fn=collate,
                                             num_workers=min(nw, 2), shuffle=False)
            sets[f"{split_name}_{mode}"] = (items, dl)
    log("eval sets: " + ", ".join(f"{k}={len(v[0])}" for k, v in sets.items()))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.05), betas=(0.9, 0.95))
    steps, warm = cfg["steps"], cfg.get("warmup", 500)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler(enabled=amp and not bf16)
    loss_fn = lambda lg, y, v: weighted_loss(lg, y, v, alpha, w50, 0.0)[0]  # noqa: E731 (val loss, no smoothing)
    words_seen = 0
    best, t_start, step = -math.inf, time.time(), 0     # -inf: a checkpoint exists even with no val set
    mf = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    loss_ema, seen, t_last = None, 0, time.time()
    budget = cfg.get("time_budget_s", 1e12)
    for b in train_dl:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        if zero_meg:
            b["x"] = torch.zeros_like(b["x"])
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            logits = model(b)
        logits = logits.float()
        ls = cfg.get("label_smoothing", 0.1)
        m = b["qmask"] & (b["y"] >= 0)
        loss, ce_v, ce51 = weighted_loss(logits[m], b["y"][m], b["v50"][m], alpha, w50, ls)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        seen += b["x"].shape[0]
        words_seen += int(m.sum())
        cur = np.array([loss.item(), ce_v.item(), ce51.item()])
        loss_ema = cur if loss_ema is None else 0.98 * loss_ema + 0.02 * cur
        if step % cfg.get("log_every", 100) == 0:
            dt = time.time() - t_last
            t_last = time.time()
            log(f"step {step} loss {loss_ema[0]:.4f} (CE_V {loss_ema[1]:.4f}, CE_51 {loss_ema[2]:.4f}) lr {sched.get_last_lr()[0]:.2e} {cfg.get('log_every', 100)/dt:.2f} it/s "
                f"elapsed {time.time()-t_start:.0f}s")
        done = step >= steps or time.time() - t_start > budget
        if step % cfg["eval_every"] == 0 or done:
            r = evaluate(model, index, sets, device, amp, log_prior50, sl, zero_meg, loss_fn, dtype)
            r.update(step=step, loss=float(loss_ema[0]), ce_v=float(loss_ema[1]), ce51=float(loss_ema[2]),
                     examples=seen, word_epochs=words_seen / max(1, n_train_words), elapsed=time.time() - t_start)
            r["val_loss"] = r.get("val_sentence/loss", float("nan"))
            score = r.get(f"val_sentence/tau{select_tau}/bacc10", -1)
            r["val_score"], r["select_tau"], r["alpha"], r["beta"] = score, select_tau, alpha, beta
            mf.write(json.dumps(r) + "\n")
            mf.flush()
            log("EVAL " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()
                                   if "/" not in k or k.endswith("tau0.5/bacc10") or k.endswith("tau0.5/bacc1")))
            if score > best:
                best = score
                torch.save(dict(model=model.state_dict(), cfg=cfg, step=step, metrics=r), os.path.join(out_dir, "best.pt"))
        if done:
            break
    mf.close()
    log(f"training done: {step} steps, best val_sentence bacc10 {best:.4f}")
    return model, best


def predict_holdout(model, index, cfg, holdout_dir, out_dir, device, log=print):
    ck = torch.load(os.path.join(out_dir, "best.pt"), map_location=device)
    model.load_state_dict(ck["model"])
    tau = float(ck["metrics"]["select_tau"])
    exs, n_rows = load_holdout(holdout_dir)

    class L(torch.utils.data.Dataset):
        def __len__(self):
            return len(exs)

        def __getitem__(self, i):
            return exs[i]

    dl = torch.utils.data.DataLoader(L(), batch_size=32, collate_fn=collate, shuffle=False)
    amp = device.type == "cuda"
    bf16 = amp and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    lg, _ = predict(model, dl, device, amp, SCORE, bool(cfg.get("zero_meg", False)),
                    dtype=torch.bfloat16 if bf16 else torch.float16)
    assert len(lg) == n_rows, (len(lg), n_rows)
    log_prior50 = np.log(index.label_prior[:50] / index.label_prior[:50].sum())
    adj = lg - tau * log_prior50
    p = np.exp(adj - adj.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    path = os.path.join(out_dir, "submission_deep.csv")
    write_submission(path, p)
    log(f"holdout: {n_rows} rows, tau={tau}, best step {ck['step']} -> {path}")
    return path
