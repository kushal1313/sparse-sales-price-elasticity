"""Sequence models: multi-task Transformer encoder (proposed) and LSTM / GRU baselines.

All share the same inputs (padded event-day sequences + mask + category + static features)
and the same two heads:
    regression head      -> continuous elasticity magnitude (softplus, >= 0)
    classification head  -> inelastic / neutral / elastic
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class Time2Vec(nn.Module):
    """Learnable encoding of continuous time (days before the price change). Handles irregular gaps
    that fixed positional encodings cannot."""

    def __init__(self, k: int):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, k - 1)

    def forward(self, t):  # t: (B, L, 1)
        return torch.cat([self.lin(t), torch.sin(self.per(t))], dim=-1)


class EncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block that also returns attention weights (for explainability)."""

    def __init__(self, d, h, ff, p):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, pad_mask):
        y = self.n1(x)
        a, w = self.attn(y, y, y, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.n2(x)))
        return x, w


class Heads(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.reg = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 1))
        self.cls = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 3))

    def forward(self, z):
        return nn.functional.softplus(self.reg(z)).squeeze(-1), self.cls(z)


class ElasticityTransformer(nn.Module):
    def __init__(self, n_feat, n_static, n_cat, d=64, h=4, layers=3, ff=128, p=0.1, t2v=8):
        super().__init__()
        self.inp = nn.Linear(n_feat, d - t2v)
        self.t2v = Time2Vec(t2v)
        self.cat = nn.Embedding(n_cat, d)
        self.static = nn.Linear(n_static, d)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([EncoderBlock(d, h, ff, p) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.heads = Heads(d, p)
        self.days_idx = None  # index of the 'days_before' feature, set by trainer

    def forward(self, x, mask, cat, static, t, return_attn=False):
        # x: (B,L,F) mask: (B,L) True=valid  t: (B,L,1) days before t0
        h = torch.cat([self.inp(x), self.t2v(t)], dim=-1)
        summary = (self.cls_token + self.cat(cat)[:, None] + self.static(static)[:, None])
        h = torch.cat([summary, h], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        attns = []
        for b in self.blocks:
            h, w = b(h, pad)
            attns.append(w)
        z = self.norm(h[:, 0])
        eps, logits = self.heads(z)
        if return_attn:
            return eps, logits, attns
        return eps, logits


class RNNModel(nn.Module):
    def __init__(self, n_feat, n_static, n_cat, kind="lstm", hidden=64, p=0.1):
        super().__init__()
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn(n_feat, hidden, num_layers=2, batch_first=True, dropout=p)
        self.cat = nn.Embedding(n_cat, hidden)
        self.static = nn.Linear(n_static, hidden)
        self.mix = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(p))
        self.heads = Heads(hidden, p)

    def forward(self, x, mask, cat, static, t=None, return_attn=False):
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, hn = self.rnn(packed)
        last = (hn[0] if isinstance(hn, tuple) else hn)[-1]
        z = self.mix(torch.cat([last, self.cat(cat), self.static(static)], dim=-1))
        return self.heads(z)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
