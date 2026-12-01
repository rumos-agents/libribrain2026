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


def evaluate(model, index, sets, device, amp, log_prior50, sl, zero_meg=False, loss_fn=None, dtype=torch.float16,
             preds=None):
    """Metrics per eval set; if `preds` is a dict, also stores raw scored logits / labels / corpus per set."""
    res = {}
    for name, (items, loader) in sets.items():
        out = predict(model, loader, device, amp, sl, zero_meg, loss_fn, dtype)
        lg, y = out[0], out[1]
        vloss = out[2] if loss_fn is not None else float("nan")
        res[f"{name}/loss"] = vloss
        corp = np.concatenate([np.full(ws.stop - ws.start, corpus_of(index.sessions[s]["task"]), dtype=object)
                               for s, _, _, ws in items])
        if len(corp) != len(y):          # queries dropped by the crop cap: fall back to pooled only
            corp = np.full(len(y), "all", dtype=object)
        keep = y >= 0
        lg, y, corp = lg[keep], y[keep], corp[keep]
        if preds is not None and name.startswith("val"):
            widx = np.concatenate([np.arange(ws.start, ws.stop) for _, _, _, ws in items])
            if len(widx) == len(keep):                   # global word index per query (for cross-model fusion)
                preds[f"{name}_widx"] = widx[keep].astype(np.int64)
            preds[f"{name}_logits"] = lg.astype(np.float16)
            preds[f"{name}_y"] = y.astype(np.int8)
            preds[f"{name}_corpus"] = corp.astype(str)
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
    if cfg.get("init_ckpt"):                         # curriculum: start from another run's weights
        sd0 = torch.load(cfg["init_ckpt"], map_location="cpu", weights_only=False)["model"]
        res = model.load_state_dict(sd0, strict=False)
        log(f"init_ckpt {cfg['init_ckpt']}: missing {len(res.missing_keys)} unexpected {len(res.unexpected_keys)}")
    zero_meg = bool(cfg.get("zero_meg", False))
    in_noise = float(cfg.get("input_noise", 0.0))
    lam_ph = float(cfg.get("phoneme_aux", 0.0))
    lam_emb = float(cfg.get("emb_aux", 0.0))
    lam_dur = float(cfg.get("dur_aux", 0.0))
    if lam_dur > 0:                                  # targets per index.npz row: log(duration), log(pause after word)
        w_ = index.w
        nx = np.full(len(w_["onset"]), np.nan)
        same_ = w_["sess"][1:] == w_["sess"][:-1]
        nx[:-1][same_] = w_["onset"][1:][same_] - w_["onset"][:-1][same_]
        pause_ = np.clip(nx - w_["dur"], 0.0, 3.0)
        tab = np.full((int(index.gidx.max()) + 1, 2), np.nan, np.float32)
        tab[index.gidx, 0] = np.log(w_["dur"] + 0.02)
        tab[index.gidx, 1] = np.log(pause_ + 0.02)
        dur_tab = torch.from_numpy(tab).to(device)
        model.dur_head = torch.nn.Linear(model.head.in_features, 2).to(device)
        log(f"dur_aux {lam_dur}: log-duration / log-pause targets for {int(np.isfinite(tab[:, 0]).sum())} words")
    lam_div = float(cfg.get("div_lambda", 0.0))
    div_refs = []
    if lam_div > 0 or cfg.get("div_cache_build"):
        tr_ = (index.w["split"] == 0) & (index.w["v50"] >= 0)
        cnt_ = np.bincount(index.w["v50"][tr_], minlength=50).astype(np.float64) + 1
        div_prior = torch.tensor(np.log(cnt_ / cnt_.sum()), dtype=torch.float32, device=device)
    if lam_div > 0 and not cfg.get("div_cache"):     # disagreement reward vs frozen reference models (portfolio study)
        for rp in cfg["div_refs"]:
            rck = torch.load(rp, map_location="cpu", weights_only=False)
            rsd = rck["model"]
            rm = build_model(rck["cfg"], rsd["head.weight"].shape[0]).to(device)
            rm.load_state_dict({k: v for k, v in rsd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
            rm.eval()
            for prm in rm.parameters():
                prm.requires_grad_(False)
            div_refs.append(rm)
        tr_ = (index.w["split"] == 0) & (index.w["v50"] >= 0)
        cnt_ = np.bincount(index.w["v50"][tr_], minlength=50).astype(np.float64) + 1
        div_prior = torch.tensor(np.log(cnt_ / cnt_.sum()), dtype=torch.float32, device=device)
        log(f"div_lambda {lam_div}: loss += lambda * corr(prior-corrected 50-word logits, mean of {len(div_refs)} refs)")
    if lam_emb > 0:                                  # contextual-embedding target table, rows = index.npz rows
        emb_tab = torch.from_numpy(np.load(cfg["emb_file"]).astype(np.float32)).to(device)
        emb_tab = F.normalize(emb_tab, dim=-1)
        model.emb_head = torch.nn.Linear(model.head.in_features, emb_tab.shape[1]).to(device)
        log(f"emb_aux {lam_emb}: table {tuple(emb_tab.shape)} from {cfg['emb_file']}")
    if lam_ph > 0:
        assert cfg["arch"] == "A1" and getattr(index, "ph", None) is not None
        assert not cfg.get("local_win"), "phoneme_aux needs patch tokens of the whole crop"
        model.ph_head = torch.nn.Linear(model.head.in_features, index.ph.n_classes).to(device)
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
    if cfg.get("train_sessions"):                     # restrict training to these session ids (probe); else all
        sids = [s["sid"] for s in index.sessions]
        index.train_sess_allowed = np.array([sids.index(x) for x in cfg["train_sessions"]])
        log(f"training restricted to {len(index.train_sess_allowed)} sessions: {cfg['train_sessions']}")
    else:
        index.train_sess_allowed = None
    crop_seed = cfg.get("crop_seed")                 # fixed crop sequence shared across runs (div cache study)
    train_dl = torch.utils.data.DataLoader(TrainCrops(index, mix=cfg.get("mix"),
                                                      seed=cfg.get("seed", 0) if crop_seed is None else int(crop_seed),
                                                      buffer_sessions=cfg.get("buffer_sessions", 8),
                                                      crops_per_unit=cfg.get("crops_per_unit", 4.0),
                                                      jitter=cfg.get("crop_jitter", 0.04), q_jitter=cfg.get("q_jitter", 0.02),
                                                      q_shift=cfg.get("q_shift", 0.0), max_crop_s=cfg.get("max_crop_s"), splice_single=bool(cfg.get("splice_single", False)),
                                                      long_words=tuple(cfg.get("long_words", (10, 20)))),
                                           batch_size=bs, collate_fn=collate, num_workers=nw, pin_memory=amp,
                                           persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None,
                                           multiprocessing_context="fork" if nw > 0 else None,
                                           timeout=900 if nw > 0 else 0)   # dead worker -> error, not a silent hang
    train_dl.dataset.broad_weight = cfg.get("broad_weight")
    train_dl.dataset.use_ph = lam_ph > 0      # lb/broad.py; set before workers start
    train_dl.dataset.use_emb = lam_emb > 0 or lam_dur > 0     # both need the per-query index row
    train_dl.dataset.deterministic = crop_seed is not None
    if cfg.get("div_cache_build"):                   # cache mode: no training, score references on the crop sequence
        _build_div_cache(cfg, index, train_dl, device, amp, dtype, log)
        return None, 0.0
    div_cache = None
    if cfg.get("div_cache"):
        dc = cfg["div_cache"]
        div_cache = dict(mean=np.load(os.path.join(dc, "mean.npy")), off=np.load(os.path.join(dc, "offsets.npy")),
                         fp=np.load(os.path.join(dc, "fp.npy")),
                         kind=json.load(open(os.path.join(dc, "meta.json"))).get("kind", "corr"))
        assert div_cache["kind"] == cfg.get("div_kind", "corr"), "div_kind differs from the cache's kind"
        div_temp = float(cfg.get("div_temp", 0.5))
        log(f"div_cache {dc}: {len(div_cache['fp'])} steps, {div_cache['off'][-1]} queries, refs "
            f"{json.load(open(os.path.join(dc, 'meta.json')))['ckpts']}")
    sets, t_ev = {}, time.time()
    for split_name, split in (("val", 1), ("trainsub", 0)):
        for mode in ("sentstart", "sentence", "word"):
            mu = cfg.get("eval_max_units") if split == 1 else cfg.get("trainsub_units", 300)
            items = eval_units(index, split, mode, max_units=mu, seed=1,
                               max_sessions=None if split == 1 else cfg.get("trainsub_sessions", 6))
            if not items:
                continue
            dl = torch.utils.data.DataLoader(EvalSet(index, items), batch_size=bs, collate_fn=collate,
                                             num_workers=0, shuffle=False)       # preloaded in RAM
            sets[f"{split_name}_{mode}"] = (items, dl)
    log("eval sets (preloaded): " + ", ".join(f"{k}={len(v[0])}" for k, v in sets.items()) + f" in {time.time() - t_ev:.0f}s")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.05), betas=(0.9, 0.95))
    steps, warm = cfg["steps"], cfg.get("warmup", 500)
    # LR schedule on PROGRESS = max(step / steps, elapsed / time budget): linear warmup, cosine to 0.
    # The run always ends exactly when the LR reaches 0, whether the step count or the budget binds first.
    # cfg plateau_cooldown_steps = N: "warmup-stable-decay" -- constant LR after warmup until validation loss
    # plateaus (early_stop_patience evaluations without improvement), then linear decay to 0 over N steps, then stop.
    cool = {"start": None, "n": int(cfg.get("plateau_cooldown_steps", 0))}

    def lr_at(step_, t_):
        prog = max(step_ / steps, (t_ - t_start) / budget if budget < 1e11 else 0.0)
        if cool["n"]:
            w = min(1.0, (step_ + 1) / warm)
            if cool["start"] is None:
                return cfg["lr"] * w, (prog if step_ >= steps else min(prog, 0.999))   # no plateau: stop at `steps`
            f = max(0.0, 1.0 - (step_ - cool["start"]) / cool["n"])
            return cfg["lr"] * w * f, (1.0 if f <= 0 else min(prog, 0.999))
        return cfg["lr"] * min(1.0, (step_ + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))), prog
    scaler = torch.amp.GradScaler(enabled=amp and not bf16)
    loss_fn = lambda lg, y, v: weighted_loss(lg, y, v, alpha, w50, 0.0)[0]  # noqa: E731 (val loss, no smoothing)
    words_seen = 0
    best, t_start, step = -math.inf, time.time(), 0     # -inf: a checkpoint exists even with no val set
    best_word = -math.inf
    stale = 0                                                  # evaluations since the last improvement
    mf = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    loss_ema, seen, t_last = None, 0, time.time()
    budget = cfg.get("time_budget_s", 1e12)
    for b in train_dl:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        if zero_meg:
            b["x"] = torch.zeros_like(b["x"])
        elif in_noise > 0:                     # Gaussian input noise (training only; x is robust-z per channel)
            b["x"] = b["x"] + in_noise * torch.randn_like(b["x"]) * b["xmask"][:, None, :].to(b["x"].dtype)
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            logits = model(b)
        logits = logits.float()
        ls = cfg.get("label_smoothing", 0.1)
        m = b["qmask"] & (b["y"] >= 0)
        loss, ce_v, ce51 = weighted_loss(logits[m], b["y"][m], b["v50"][m], alpha, w50, ls)
        if lam_ph > 0:                                   # frame-level phoneme loss on patch tokens
            zp = model._z_patches
            st = model.stride
            lab = b["ph"][:, st // 2::st][:, :zp.shape[1]]
            ok = lab >= 0
            if ok.any():
                ph_lg = model.ph_head(model.norm(zp[:, :lab.shape[1]][ok]).float())
                loss_ph = F.cross_entropy(ph_lg, lab[ok])
                loss = loss + lam_ph * loss_ph
                ce51 = loss_ph.detach()                  # logged in the CE_51 slot when alpha == 0
        if lam_emb > 0:                                  # cosine loss: query output -> LM embedding of the true word
            ei = b["emb_idx"]
            me = b["qmask"] & (ei >= 0)
            if me.any():
                tgt = emb_tab[ei[me]]
                okt = tgt.norm(dim=-1) > 0                   # rows without an embedding (truncated units) are 0
                if okt.any():
                    pred = F.normalize(model.emb_head(model.norm(model._z_queries[me][okt]).float()), dim=-1)
                    loss_emb = (1 - (pred * tgt[okt]).sum(-1)).mean()
                    loss = loss + lam_emb * loss_emb
                    ce51 = loss_emb.detach()                 # logged in the CE_51 slot when alpha == 0
        if lam_dur > 0:                                  # Huber regression: where does the word end / how long the pause
            ei = b["emb_idx"]
            md = b["qmask"] & (ei >= 0)
            if md.any():
                tgt = dur_tab[ei[md]]
                pr = model.dur_head(model.norm(model._z_queries[md]).float())
                okd = torch.isfinite(tgt)
                if okd.any():
                    loss_dur = F.smooth_l1_loss(pr[okd], tgt[okd], beta=0.5)
                    loss = loss + lam_dur * loss_dur
                    ce51 = loss_dur.detach()                 # logged in the CE_51 slot when alpha == 0
        if lam_div > 0 and div_cache is not None and step < len(div_cache["fp"]):   # cached reference targets
            mq = b["qmask"]
            if abs(_batch_fp(b) - float(div_cache["fp"][step])) > 1e-3 * max(1.0, abs(float(div_cache["fp"][step]))):
                raise RuntimeError(f"div_cache fingerprint mismatch at step {step}: crop sequence not reproduced")
            o0, o1 = int(div_cache["off"][step]), int(div_cache["off"][step + 1])
            zr = torch.from_numpy(div_cache["mean"][o0:o1].astype(np.float32)).to(device)
            if div_cache["kind"] == "hitcorr":           # correlation of soft true-word hits with the refs' mean hit
                v_ = b["v50"][mq]
                ok_ = v_ >= 0
                hm = _soft_hit(logits[mq][:, :50], v_, div_prior, div_temp)[ok_]
                hr = zr[:, 0][ok_]
                hm_c, hr_c = hm - hm.mean(), hr - hr.mean()
                a_ = (hm_c * hr_c).sum() / (hm_c.norm() * hr_c.norm() + 1e-6)
            elif div_cache["kind"] == "top10":           # soft top-10 overlap with the refs' mean membership
                a_ = (_soft10(logits[mq][:, :50], div_prior, div_temp) * zr).sum(-1) / 10
            else:                                        # per-row logit correlation
                a_ = (_stdz50(logits[mq][:, :50], div_prior) * zr).mean(-1)
            loss_div = a_.mean()
            div_tgt = cfg.get("div_target")              # hinge: no reward below the target agreement
            if div_tgt is None:
                pen = loss_div
            elif cfg.get("div_hinge", "row") == "mean":  # hinge on the batch-mean agreement (the derived target)
                pen = torch.relu(loss_div - float(div_tgt))
            else:                                        # per-row hinge (first chain; penalises confident rows)
                pen = torch.relu(a_ - float(div_tgt)).mean()
            loss = loss + lam_div * pen
            if step % int(cfg.get("log_every", 500)) == 0:
                log(f"  div corr with cached refs {loss_div.item():.3f} (step {step})")
        elif lam_div > 0 and div_cache is None:          # online references (slow: one forward per ref per step)
            mq = b["qmask"]
            with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=amp):
                rz = [rm(b).float()[mq][:, :50] for rm in div_refs]

            def _stdz(t):
                t = t - div_prior
                t = t - t.mean(-1, keepdim=True)
                return t / (t.std(-1, keepdim=True) + 1e-6)
            zr = _stdz(torch.stack([_stdz(r_) for r_ in rz]).mean(0) + div_prior)
            loss_div = (_stdz(logits[mq][:, :50]) * zr).mean(-1).mean()
            loss = loss + lam_div * loss_div
            if step % int(cfg.get("log_every", 500)) == 0:
                log(f"  div corr with refs {loss_div.item():.3f} (step {step})")
        cur_lr = lr_at(step, time.time())[0]            # LR for THIS step (warmup applies from step 0)
        for gp in opt.param_groups:
            gp["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        progress = lr_at(step, time.time())[1]          # progress after this step (for the stop rule)
        step += 1
        for frac in cfg.get("save_ckpt_progress", []):  # fixed checkpoints (train_all has no validation)
            tag = f"ckpt_p{int(round(frac * 100)):03d}.pt"
            if progress >= frac and not os.path.exists(os.path.join(out_dir, tag)):
                torch.save(dict(model=model.state_dict(), cfg=cfg, step=step, metrics=dict(progress=progress,
                           word_epochs=words_seen / max(1, n_train_words), val_score=float("nan"))), os.path.join(out_dir, tag))
                log(f"saved {tag} at step {step} (progress {progress:.2f}, {words_seen / max(1, n_train_words):.1f} passes)")
        seen += b["x"].shape[0]
        words_seen += int(m.sum())
        cur = np.array([loss.item(), ce_v.item(), ce51.item()])
        loss_ema = cur if loss_ema is None else 0.98 * loss_ema + 0.02 * cur
        if step % cfg.get("log_every", 100) == 0:
            dt = time.time() - t_last
            t_last = time.time()
            log(f"step {step} loss {loss_ema[0]:.4f} (CE_V {loss_ema[1]:.4f}, CE_51 {loss_ema[2]:.4f}) lr {cur_lr:.2e} prog {progress:.2f} {cfg.get('log_every', 100)/dt:.2f} it/s "
                f"elapsed {time.time()-t_start:.0f}s")
        done = progress >= 1.0 or step >= cfg.get("stop_step", 10 ** 12)   # stop_step: end early, schedule unchanged
        if step % cfg["eval_every"] == 0 or done:
            preds = {}
            r = evaluate(model, index, sets, device, amp, log_prior50, sl, zero_meg, loss_fn, dtype, preds=preds)
            r.update(step=step, loss=float(loss_ema[0]), ce_v=float(loss_ema[1]), ce51=float(loss_ema[2]),
                     examples=seen, word_epochs=words_seen / max(1, n_train_words), elapsed=time.time() - t_start)
            r["val_loss"] = r.get("val_sentence/loss", float("nan"))
            sel_set = cfg.get("select_set", "val_sentstart")      # holdout-like: sentence starts after silence
            score = r.get(f"{sel_set}/tau{select_tau}/bacc10", -1)
            if cfg.get("select_on_loss", False):                 # select / early-stop on validation LOSS (smoother)
                score = -float(r.get("val_loss", float("inf")))
            r["select_set"] = sel_set
            r["val_score"], r["select_tau"], r["alpha"], r["beta"] = score, select_tau, alpha, beta
            mf.write(json.dumps(r) + "\n")
            mf.flush()
            log("EVAL " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()
                                   if "/" not in k or k.endswith("tau0.5/bacc10") or k.endswith("tau0.5/bacc1")))
            if score > best:
                best = score
                stale = 0
                torch.save(dict(model=model.state_dict(), cfg=cfg, step=step, metrics=r), os.path.join(out_dir, "best.pt"))
                np.savez_compressed(os.path.join(out_dir, "val_preds_best.npz"), step=step, **preds)
            else:
                stale += 1
                pat = cfg.get("early_stop_patience")
                if pat and stale >= pat and cool["n"] and cool["start"] is None:   # plateau: start the cooldown
                    cool["start"] = step
                    stale = -10 ** 9                           # no early stop during the cooldown
                    log(f"plateau at step {step}: linear LR cooldown to 0 over {cool['n']} steps")
                elif pat and stale >= pat and not cool["n"]:   # no improvement for `pat` evaluations: stop
                    log(f"early stop at step {step}: no validation improvement for {stale} evaluations")
                    done = True
            wscore = r.get(f"val_word/tau{select_tau}/bacc10", -1)
            if cfg.get("save_best_word", True) and wscore > best_word:   # isolated-word rows may want a later ckpt
                best_word = wscore
                torch.save(dict(model=model.state_dict(), cfg=cfg, step=step, metrics=r),
                           os.path.join(out_dir, "best_word.pt"))
            if done:
                np.savez_compressed(os.path.join(out_dir, "val_preds_last.npz"), step=step, **preds)
            if cfg.get("save_preds_every_eval", True):      # learning dynamics (e.g. MEG gain beyond duration)
                os.makedirs(os.path.join(out_dir, "val_preds_steps"), exist_ok=True)
                np.savez_compressed(os.path.join(out_dir, "val_preds_steps", f"step{step:06d}.npz"), step=step,
                                    **{k: v for k, v in preds.items() if k.startswith(("val_word", "val_sentstart"))})
        if done:
            break
    mf.close()
    torch.save(dict(model=model.state_dict(), cfg=cfg, step=step, metrics=dict(word_epochs=words_seen / max(1, n_train_words),
               val_score=float("nan"), select_tau=select_tau)), os.path.join(out_dir, "last.pt"))
    log(f"training done: {step} steps, best {cfg.get('select_set', 'val_sentstart')} bacc10 {best:.4f}")
    return model, best


def predict_holdout(model, index, cfg, holdout_dir, out_dir, device, log=print):
    ck_name = "last.pt" if cfg.get("train_all", False) else "best.pt"
    ck = torch.load(os.path.join(out_dir, ck_name), map_location=device, weights_only=False)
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


def _stdz50(t, prior):
    """prior-corrected, per-row standardised 50-word logits"""
    t = t - prior
    t = t - t.mean(-1, keepdim=True)
    return t / (t.std(-1, keepdim=True) + 1e-6)


def _soft10(t, prior, temp):
    """soft top-10 membership of the 50 words: sigmoid((z - z_10th) / temp), z = prior-corrected logits"""
    z = t - prior
    t10 = torch.topk(z, 10, dim=-1).values[:, -1:].detach()
    return torch.sigmoid((z - t10) / temp)


def _soft_hit(t, v50, prior, temp):
    """soft indicator that the TRUE word is in the top-10: sigmoid((z_true - z_10th) / temp); 0 where v50 < 0"""
    z = t - prior
    t10 = torch.topk(z, 10, dim=-1).values[:, -1]
    zt = z.gather(1, v50.clamp(min=0)[:, None])[:, 0]
    return torch.sigmoid((zt - t10) / temp) * (v50 >= 0).float()


def _batch_fp(b):
    """fingerprint of a training batch (crop sequence check): labels + query times of the real queries"""
    mq = b["qmask"]
    return float(b["y"][mq].clamp(min=0).double().sum() + 1000.0 * b["q"][mq].double().sum() + mq.sum().double())


def _load_ref(path, device):
    rck = torch.load(path, map_location="cpu", weights_only=False)
    rsd = rck["model"]
    rm = build_model(rck["cfg"], rsd["head.weight"].shape[0]).to(device)
    rm.load_state_dict({k: v for k, v in rsd.items() if not k.startswith(("ph_head.", "emb_head.", "dur_head."))})
    return rm.eval()


def _build_div_cache(cfg, index, train_dl, device, amp, dtype, log):
    """Score reference checkpoints on the first S batches of the (deterministic) crop sequence and ADD their
    standardised 50-word logits to the running sum in cfg div_cache_build.out; writes mean.npy (fp16, re-standardised
    mean), offsets.npy, fp.npy (batch fingerprints; must match an existing cache exactly), sum.npy, meta.json."""
    spec = cfg["div_cache_build"]
    out, S = spec["out"], int(spec["steps"])
    kind, temp = cfg.get("div_kind", "corr"), float(cfg.get("div_temp", 0.5))
    os.makedirs(out, exist_ok=True)
    assert cfg.get("crop_seed") is not None, "div cache needs a fixed crop_seed"
    tr_ = (index.w["split"] == 0) & (index.w["v50"] >= 0)
    cnt_ = np.bincount(index.w["v50"][tr_], minlength=50).astype(np.float64) + 1
    prior = torch.tensor(np.log(cnt_ / cnt_.sum()), dtype=torch.float32, device=device)
    refs = [_load_ref(p, device) for p in spec["ckpts"]]
    chunks, offs, fps = [], [0], []
    t0 = time.time()
    it = iter(train_dl)
    with torch.no_grad():
        for st in range(S):
            b = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
            mq = b["qmask"]
            acc = None
            for rm in refs:
                with torch.autocast(device.type, dtype=dtype, enabled=amp):
                    lg_ = rm(b).float()[mq][:, :50]
                if kind == "hitcorr":
                    z = _soft_hit(lg_, b["v50"][mq], prior, temp)[:, None]
                else:
                    z = _soft10(lg_, prior, temp) if kind == "top10" else _stdz50(lg_, prior)
                acc = z if acc is None else acc + z
            chunks.append(acc.cpu().numpy().astype(np.float32))
            offs.append(offs[-1] + int(mq.sum()))
            fps.append(_batch_fp(b))
            if st % 2000 == 0:
                log(f"  div cache build: step {st}/{S} ({time.time() - t0:.0f}s)")
    add = np.concatenate(chunks)
    offs, fps = np.array(offs, dtype=np.int64), np.array(fps)
    meta_p = os.path.join(out, "meta.json")
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        o_old, f_old = np.load(os.path.join(out, "offsets.npy")), np.load(os.path.join(out, "fp.npy"))
        if not (np.array_equal(o_old, offs) and np.allclose(f_old, fps, rtol=1e-6, atol=1e-3)):
            raise RuntimeError("div cache build: crop sequence differs from the existing cache (not deterministic)")
        assert meta.get("kind", "corr") == kind, "cache kind mismatch"
        tot = np.load(os.path.join(out, "sum.npy")) + add
        meta["ckpts"] += list(spec["ckpts"])
    else:
        tot, meta = add, dict(ckpts=list(spec["ckpts"]), steps=S, crop_seed=cfg["crop_seed"], kind=kind, temp=temp)
    m = tot / len(meta["ckpts"])
    if kind == "corr":                               # corr: re-standardise the mean; top10/hitcorr: mean as is
        m = (m - m.mean(-1, keepdims=True)) / (m.std(-1, keepdims=True) + 1e-6)
    np.save(os.path.join(out, "sum.npy"), tot.astype(np.float32))
    np.save(os.path.join(out, "mean.npy"), m.astype(np.float16))
    np.save(os.path.join(out, "offsets.npy"), offs)
    np.save(os.path.join(out, "fp.npy"), fps)
    json.dump(meta, open(meta_p, "w"), indent=1)
    log(f"div cache {out}: {len(meta['ckpts'])} refs, {offs[-1]} queries over {S} steps ({time.time() - t0:.0f}s)")
