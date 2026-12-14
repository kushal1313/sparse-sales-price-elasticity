"""Model inputs. Everything here only looks at days strictly BEFORE the episode's price change t0.

Sequence models: variable-length sequences of *event-days* (days with any activity or a price move),
most recent `max_history`, with the gap between events as a feature (sparse, irregular sequences).
Tabular models: hand-crafted history aggregates, including history-based log-log elasticities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEMAND_SCORE_WEIGHTS, EpisodeConfig

SEQ_FEATURES = [
    "log_views", "log_carts", "log_removes", "log_checkouts", "log_attempts", "log_purchases",
    "cart_rate", "purchase_rate", "log_rel_price", "dlogp_prev", "log_market", "festival",
    "dow_sin", "dow_cos", "log_gap", "has_checkout_signals", "days_before", "log_ds_norm",
]
STATIC_FEATURES = ["log_price", "log_hist_len", "log_age"]


def history_slice(t0_idx: int, cfg: EpisodeConfig) -> slice:
    """Only days strictly before the price change. Tested in tests/test_leakage.py."""
    return slice(0, t0_idx)


def build_sequence(a: dict, mi: np.ndarray, t0_idx: int, cfg: EpisodeConfig) -> np.ndarray:
    sl = history_slice(t0_idx, cfg)
    days = a["day"][sl]
    price = a["price"][sl]
    logp = np.log(price)
    act = (a["views"][sl] + a["carts"][sl] + a["purchases"][sl]) > 0
    moved = np.r_[False, np.abs(np.diff(logp)) > 1e-9]
    idx = np.where(act | moved)[0]
    if len(idx) == 0:
        idx = np.array([len(days) - 1])
    idx = idx[-cfg.max_history:]
    d = days[idx]
    v, c, r = a["views"][sl][idx], a["carts"][sl][idx], a["removes"][sl][idx]
    k, at, p = a["checkouts"][sl][idx], a["attempts"][sl][idx], a["purchases"][sl][idx]
    ds = sum(w * a[n][sl][idx] for n, w in DEMAND_SCORE_WEIGHTS.items())
    lp = logp[idx]
    ref = logp[-1]  # current price just before the change
    gap = np.diff(np.r_[d[0] - 1, d])
    t0_day = a["day"][t0_idx - 1] + 1  # densified days are contiguous; works for t0 = "today" too
    m = mi[d]
    dow = d % 7
    feats = np.stack([
        np.log1p(v), np.log1p(c), np.log1p(r), np.log1p(k), np.log1p(at), np.log1p(p),
        c / (v + 1), p / (c + 1), lp - ref, np.diff(np.r_[lp[0], lp]), np.log(m), a["festival"][sl][idx],
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), np.log1p(gap),
        a["has_checkout_signals"][sl][idx], (t0_day - d) / 60.0, np.log1p(ds) - np.log(m),
    ], axis=1)
    return feats.astype(np.float32)


def _slope(y, x):
    if len(x) < 4 or np.var(x) < 1e-4:
        return np.nan
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def build_flat(a: dict, mi: np.ndarray, t0_idx: int) -> dict:
    sl = slice(0, t0_idx)
    days = a["day"][sl]
    m = mi[days]
    logp = np.log(a["price"][sl])
    ds = sum(w * a[n][sl] for n, w in DEMAND_SCORE_WEIGHTS.items())
    out = {
        "hist_len": len(days), "log_price": logp[-1], "std_logp": float(np.std(logp)),
        "n_changes": int((np.abs(np.diff(logp)) > 0.03).sum()), "fest_share": float(a["festival"][sl].mean()),
        "has_checkout_signals": float(a["has_checkout_signals"][t0_idx - 1]),
    }
    for n in ("views", "carts", "checkouts", "purchases"):
        x = a[n][sl]
        out[f"rate_{n}"] = float(x.mean())
        # history elasticity: slope of log normalised counts on log price (negated)
        out[f"hist_eps_{n}"] = -_slope(np.log((x + 0.5) / m), logp)
    out["hist_eps_ds"] = -_slope(np.log((ds + 0.5) / m), logp)
    out["cart_rate"] = float(a["carts"][sl].sum() / (a["views"][sl].sum() + 1))
    out["conv_rate"] = float(a["purchases"][sl].sum() / (a["carts"][sl].sum() + 1))
    out["log_ds"] = float(np.log1p(ds.sum()))
    return out


@dataclass
class Dataset:
    seqs: list  # list of (L_i, F) float32 arrays
    static: np.ndarray  # (N, S)
    category: np.ndarray  # (N,)
    flat: pd.DataFrame
    meta: pd.DataFrame  # episode rows (targets, ids, true elasticity if simulated)


def build_dataset(ep: pd.DataFrame, dense: dict, mi: np.ndarray, cfg: EpisodeConfig) -> Dataset:
    seqs, static, flats = [], [], []
    for row in ep.itertuples(index=False):
        a = dense[row.product_id]
        t0 = row.t0_idx
        s = build_sequence(a, mi, t0, cfg)
        seqs.append(s)
        static.append([np.log(a["price"][t0 - 1]), np.log1p(len(s)), np.log1p(t0)])
        f = build_flat(a, mi, t0)
        f["category"] = row.category
        flats.append(f)
    return Dataset(seqs, np.asarray(static, np.float32), ep["category"].to_numpy(np.int64),
                   pd.DataFrame(flats), ep.reset_index(drop=True))


class Scaler:
    """Standardise sequence + static features using TRAIN statistics only."""

    def fit(self, ds: Dataset) -> "Scaler":
        allx = np.concatenate(ds.seqs)
        self.mu, self.sd = allx.mean(0), allx.std(0) + 1e-6
        # keep binary / bounded features unscaled
        for j, n in enumerate(SEQ_FEATURES):
            if n in ("festival", "has_checkout_signals", "dow_sin", "dow_cos"):
                self.mu[j], self.sd[j] = 0.0, 1.0
        self.smu, self.ssd = ds.static.mean(0), ds.static.std(0) + 1e-6
        return self

    def transform_seq(self, s: np.ndarray) -> np.ndarray:
        return ((s - self.mu) / self.sd).astype(np.float32)

    def transform_static(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.smu) / self.ssd).astype(np.float32)

    def state(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("mu", "sd", "smu", "ssd")}

    @classmethod
    def from_state(cls, st: dict) -> "Scaler":
        s = cls()
        for k, v in st.items():
            setattr(s, k, np.asarray(v, np.float32))
        return s
