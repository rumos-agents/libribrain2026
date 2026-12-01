"""MEG front-ends after Defossez et al. 2023 / d'Ascoli et al. 2025, used as alternatives to the plain
strided conv stem of ViT1D:

  LowpassDecimate : fixed windowed-sinc low-pass (min(40 Hz, 0.9 x new Nyquist) = 22.5 Hz for 50 Hz) +
                    decimation (250 -> 50 Hz), depthwise.
  SpatialAttention: each of n_out virtual channels is a softmax-weighted mix of the 306 sensors, the
                    weights a learned Fourier function of the sensor's 2-D layout position (+ dropout of a
                    random sensor region during training). Channel triplets share a position.
  DilatedBlocks   : residual 1-D conv blocks with growing dilation (GELU), each ending in a GLU conv.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import N_CH, SFREQ

POS_FILE = __file__.replace("lb/brain.py", "data/sensor_positions_clinical.npy")


class LowpassDecimate(nn.Module):
    def __init__(self, cutoff=40.0, decim=5, taps=101):
        super().__init__()
        n = torch.arange(taps, dtype=torch.float64) - (taps - 1) / 2
        cutoff = min(cutoff, 0.9 * SFREQ / decim / 2)   # anti-alias: never above 0.9 x the new Nyquist
        self.cutoff = cutoff
        fc = cutoff / SFREQ
        h = 2 * fc * torch.sinc(2 * fc * n) * torch.hamming_window(taps, periodic=False, dtype=torch.float64)
        h = (h / h.sum()).float()
        self.register_buffer("kernel", h.view(1, 1, -1).repeat(N_CH, 1, 1))
        self.decim, self.pad = decim, (taps - 1) // 2

    def forward(self, x):                                   # B,306,T -> B,306,ceil(T/decim)
        return F.conv1d(F.pad(x, (self.pad, self.pad)), self.kernel, stride=self.decim, groups=N_CH)


class SpatialAttention(nn.Module):
    def __init__(self, n_out=270, k=16, drop_radius=0.2, positions=None):
        super().__init__()
        pos = torch.tensor(np.load(POS_FILE) if positions is None else positions, dtype=torch.float32)  # 306,2 in [0,1]
        self.register_buffer("pos", pos)
        fx, fy = torch.meshgrid(torch.arange(k), torch.arange(k), indexing="ij")
        self.register_buffer("freqs", torch.stack([fx.flatten(), fy.flatten()], 1).float())   # k*k,2
        self.weight_re = nn.Parameter(torch.randn(n_out, k * k) / k)
        self.weight_im = nn.Parameter(torch.randn(n_out, k * k) / k)
        self.drop_radius = drop_radius

    def forward(self, x):                                   # B,306,T -> B,n_out,T
        ph = 2 * math.pi * self.pos @ self.freqs.T          # 306, k*k
        logits = self.weight_re @ torch.cos(ph).T + self.weight_im @ torch.sin(ph).T   # n_out, 306
        if self.training and self.drop_radius > 0:          # drop all sensors within a random disc
            c = torch.rand(2, device=x.device)
            far = ((self.pos - c) ** 2).sum(1).sqrt() > self.drop_radius
            logits = logits.masked_fill(~far[None], float("-inf"))
        w = torch.softmax(logits, dim=-1)
        return torch.einsum("oc,bct->bot", w, x)


class DilatedBlocks(nn.Module):
    def __init__(self, c_in, d=320, n_blocks=5, dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(c_in, d, 1)
        self.blocks = nn.ModuleList()
        for k in range(n_blocks):
            d1, d2 = 2 ** ((2 * k) % 5), 2 ** ((2 * k + 1) % 5)
            self.blocks.append(nn.ModuleDict(dict(
                c1=nn.Conv1d(d, d, 3, padding=d1, dilation=d1), n1=nn.GroupNorm(1, d),
                c2=nn.Conv1d(d, d, 3, padding=d2, dilation=d2), n2=nn.GroupNorm(1, d),
                c3=nn.Conv1d(d, 2 * d, 3, padding=1))))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + self.drop(F.gelu(b["n1"](b["c1"](h))))
            h = h + self.drop(F.gelu(b["n2"](b["c2"](h))))
            h = F.glu(b["c3"](h), dim=1)
        return h
