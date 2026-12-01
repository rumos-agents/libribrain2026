"""Models. All take a batch dict (x: B,306,T; xmask: B,T; q: B,Q seconds; qmask: B,Q) and return
logits (B, Q, V) over the training vocabulary.

A0  LinearWindow: per query, the 1 s window from its onset, avg-pooled to 25 Hz, one linear layer.
A1  ViT1D: conv stem along time (sensors = channels, no layout), patch tokens + one query token per
    word onset, pre-norm transformer encoder, linear head on the query outputs.

Subject embedding (cfg subject_embed, batch key subj = subject number, 0 = main subject):
  "none" (default): no parameters, forward identical to the subject-free model;
  "binary": 2 ids (main sub-0 vs any broad subject); "per_subject": 33 ids (sub-0..32).
  ViT1D adds the learned subject vector to every patch token (after the stem) and every query token.
  LinearWindow gets a learned per-subject output bias (zero-initialised).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import N_CH, SFREQ


def gather_windows(x, q, win=250):
    """x: B,C,T; q: B,Q seconds -> B,Q,C,win (zero-padded past the end)."""
    B, C, T = x.shape
    xp = F.pad(x, (0, win))
    start = (q * SFREQ).round().long().clamp(0, T)                     # B,Q
    idx = start[..., None] + torch.arange(win, device=x.device)        # B,Q,win
    idx = idx[:, :, None, :].expand(-1, -1, C, -1)                     # B,Q,C,win
    src = xp[:, None].expand(-1, q.shape[1], -1, -1)                   # B,Q,C,T+win
    return torch.gather(src, 3, idx)


def subject_ids(subj, mode):
    """Subject number (B,) -> embedding row: binary -> 0 main / 1 other; per_subject -> the number."""
    return (subj != 0).long() if mode == "binary" else subj


def make_subject_table(mode, d, zero=False):
    """None for mode 'none' (no parameters, no RNG use), else an Embedding with 2 or 33 rows."""
    assert mode in ("none", "binary", "per_subject"), mode
    if mode == "none":
        return None
    e = nn.Embedding(2 if mode == "binary" else 33, d)
    if zero:
        nn.init.zeros_(e.weight)
    else:
        nn.init.normal_(e.weight, std=0.02)
    return e


class LinearWindow(nn.Module):
    def __init__(self, n_out, pool=10, win=250, subject_embed="none"):
        super().__init__()
        self.pool, self.win = pool, win
        self.lin = nn.Linear(N_CH * (win // pool), n_out)
        self.subject_embed = subject_embed
        self.subj_bias = make_subject_table(subject_embed, n_out, zero=True)   # per-subject output bias

    def forward(self, b):
        w = gather_windows(b["x"], b["q"], self.win)                   # B,Q,C,win
        B, Q, C, W = w.shape
        w = w.reshape(B, Q, C, W // self.pool, self.pool).mean(-1)
        out = self.lin(w.reshape(B, Q, -1))
        if self.subj_bias is not None:
            out = out + self.subj_bias(subject_ids(b["subj"], self.subject_embed))[:, None]
        return out


class TimeEmbed(nn.Module):
    """Continuous time (s) -> d, via sinusoids from 0.05 Hz to 60 Hz."""

    def __init__(self, d, n_freq=48):
        super().__init__()
        f = torch.logspace(math.log10(0.05), math.log10(60.0), n_freq)
        self.register_buffer("w", 2 * math.pi * f)
        self.proj = nn.Linear(2 * n_freq, d)

    def forward(self, t):
        a = t[..., None] * self.w
        return self.proj(torch.cat([a.sin(), a.cos()], -1))


class ViT1D(nn.Module):
    def __init__(self, n_out, d=384, depth=8, heads=6, stem=(256,), stride=8, dropout=0.1, mlp=4,
                 subject_embed="none"):
        super().__init__()
        assert stride in (2, 4, 8, 16)
        layers, c, s = [], N_CH, 1
        widths = list(stem) + [d]
        n_down = int(math.log2(stride))
        for i in range(n_down):
            co = widths[min(i, len(widths) - 1)] if i < n_down - 1 else d
            layers += [nn.Conv1d(c, co, 7 if i == 0 else 5, stride=2, padding=3 if i == 0 else 2), nn.GELU()]
            c, s = co, s * 2
        self.stem = nn.Sequential(*layers)
        self.stride = stride
        self.temb = TimeEmbed(d)
        self.query = nn.Parameter(torch.zeros(d))
        self.kind = nn.Parameter(torch.zeros(2, d))                     # patch vs query type embedding
        nn.init.normal_(self.query, std=0.02)
        nn.init.normal_(self.kind, std=0.02)
        enc = nn.TransformerEncoderLayer(d, heads, mlp * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)
        # created last so that, for a given seed, all other parameters initialise exactly as with "none"
        self.subject_embed = subject_embed
        self.subj = make_subject_table(subject_embed, d)

    def forward(self, b):
        x, xmask, q, qmask = b["x"], b["xmask"], b["q"], b["qmask"]
        h = self.stem(x).transpose(1, 2)                               # B,N,d
        N = h.shape[1]
        tc = (torch.arange(N, device=x.device) * self.stride + self.stride / 2) / SFREQ
        h = h + self.temb(tc)[None] + self.kind[0]
        valid_len = xmask.sum(1)                                       # B
        pmask = (torch.arange(N, device=x.device)[None] * self.stride) < valid_len[:, None]
        qt = self.query + self.temb(q) + self.kind[1]                  # B,Q,d
        if self.subj is not None:                                      # subject vector on every token
            se = self.subj(subject_ids(b["subj"], self.subject_embed))[:, None]   # B,1,d
            h, qt = h + se, qt + se
        z = torch.cat([h, qt], 1)
        keep = torch.cat([pmask, qmask], 1)
        z = self.enc(z, src_key_padding_mask=~keep)
        return self.head(self.norm(z[:, N:]))


def build_model(cfg, n_out):
    if cfg["arch"] == "A0":
        return LinearWindow(n_out, subject_embed=cfg.get("subject_embed", "none"))
    if cfg["arch"] == "A1":
        return ViT1D(n_out, d=cfg.get("d", 384), depth=cfg.get("depth", 8), heads=cfg.get("heads", 6),
                     stride=cfg.get("stride", 8), dropout=cfg.get("dropout", 0.1),
                     subject_embed=cfg.get("subject_embed", "none"))
    raise ValueError(cfg["arch"])
