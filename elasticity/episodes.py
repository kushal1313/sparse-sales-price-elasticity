"""Price-change episodes and leakage-safe elasticity targets.

Issue 3 (leakage): for an episode at change day t0
    model INPUT  = history strictly before t0          (built in features.py)
    model TARGET = response in [t0-W, t0) vs [t0, t0+W)  (built here)
and train / val / test are split BY PRODUCT, so no product's later episodes leak into another split.

Issue 4 (zero sales): the target blends
    purchase arc elasticity      (exact but noisy / undefined when sales ~ 0)
    funnel demand-score elasticity calibrated to purchase scale on dense products
weighted by purchase reliability, then shrunk toward the category mean when volume is low.

Issue 6 (confounding): counts are divided by a market traffic index (festival + weekday swings),
so a festival lift is not credited to the discount that happened at the same time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEMAND_SCORE_WEIGHTS, EpisodeConfig

COUNT_COLS = ["views", "carts", "removes", "checkouts", "attempts", "purchases"]


def densify(panel: pd.DataFrame) -> dict[int, dict[str, np.ndarray]]:
    """Per product: contiguous daily arrays from first to last observed day (zero-filled counts,
    forward-filled price)."""
    out = {}
    for pid, g in panel.groupby("product_id", sort=True):
        days = np.arange(g["day"].min(), g["day"].max() + 1)
        g = g.set_index("day").reindex(days)
        arr = {c: g[c].fillna(0).to_numpy(float) for c in COUNT_COLS}
        arr["price"] = g["price"].ffill().bfill().to_numpy(float)
        arr["festival"] = g["festival"].fillna(0).to_numpy(float)
        arr["has_checkout_signals"] = g["has_checkout_signals"].ffill().bfill().to_numpy(float)
        arr["day"] = days
        arr["category"] = int(g["category"].dropna().iloc[0])
        out[int(pid)] = arr
    return out


def market_index(panel: pd.DataFrame) -> np.ndarray:
    """Day-level traffic index = actual views / views expected from the products live that day.
    Captures festivals, weekdays and trends without being inflated by new product launches."""
    m = panel.groupby("product_id")["views"].transform("mean")
    g = pd.DataFrame({"day": panel["day"], "v": panel["views"], "m": m}).groupby("day").sum()
    idx = (g["v"] + 1) / (g["m"] + 1)
    idx = idx / idx.mean()
    return idx.reindex(np.arange(panel["day"].max() + 1)).fillna(1.0).to_numpy(float)


def demand_score(a: dict, sl: slice) -> float:
    return float(sum(w * a[k][sl].sum() for k, w in DEMAND_SCORE_WEIGHTS.items()))


def find_episodes(dense: dict, mi: np.ndarray, cfg: EpisodeConfig) -> pd.DataFrame:
    W, rows = cfg.window, []
    for pid, a in dense.items():
        logp = np.log(a["price"])
        D = len(logp)
        changes = np.where(np.abs(np.diff(logp)) >= cfg.min_abs_dlogp)[0] + 1
        bounds = np.concatenate([[0], changes, [D]])
        for j in range(1, len(bounds) - 1):
            t0 = int(bounds[j])
            # clean constant-price segments on both sides of the change, capped at W days
            lo, hi = max(int(bounds[j - 1]), t0 - W), min(int(bounds[j + 1]), t0 + W)
            if t0 - lo < cfg.min_segment or hi - t0 < cfg.min_segment:
                continue
            pre, post = slice(lo, t0), slice(t0, hi)
            dlogp = logp[post].mean() - logp[pre].mean()
            if abs(dlogp) < cfg.min_abs_dlogp:
                continue
            days = a["day"]
            row = {"pre_days": t0 - lo, "post_days": hi - t0, "product_id": pid, "category": a["category"], "t0_idx": int(t0), "t0_day": int(days[t0]),
                   "dlogp": float(dlogp), "price_pre": float(np.exp(logp[pre].mean())),
                   "price_post": float(np.exp(logp[post].mean())),
                   "exp_pre": float(mi[days[pre]].sum()), "exp_post": float(mi[days[post]].sum()),
                   "fest_pre": float(a["festival"][pre].mean()), "fest_post": float(a["festival"][post].mean()),
                   "has_checkout_signals": float(a["has_checkout_signals"][t0 - 1])}
            for c in ("views", "carts", "checkouts", "purchases"):
                row[f"{c}_pre"] = float(a[c][pre].sum())
                row[f"{c}_post"] = float(a[c][post].sum())
            row["ds_pre"], row["ds_post"] = demand_score(a, pre), demand_score(a, post)
            rows.append(row)
    return pd.DataFrame(rows)


def _arc(x_pre, x_post, e_pre, e_post, dlogp, alpha):
    return -(np.log((x_post + alpha) / e_post) - np.log((x_pre + alpha) / e_pre)) / dlogp


def add_raw_targets(ep: pd.DataFrame, cfg: EpisodeConfig) -> pd.DataFrame:
    a = cfg.pseudo_count
    ep = ep.copy()
    # naive: what the abstract implicitly does - sales only, no market normalisation
    ep["target_naive"] = _arc(ep.purchases_pre, ep.purchases_post, ep.pre_days, ep.post_days, ep.dlogp, a)
    ep["eps_purchase"] = _arc(ep.purchases_pre, ep.purchases_post, ep.exp_pre, ep.exp_post, ep.dlogp, a)
    ep["eps_funnel"] = _arc(ep.ds_pre, ep.ds_post, ep.exp_pre, ep.exp_post, ep.dlogp, a)
    ep["purchases_tot"] = ep.purchases_pre + ep.purchases_post
    ep["ds_tot"] = ep.ds_pre + ep.ds_post
    ep["sample_weight"] = np.clip(np.abs(ep.dlogp) / 0.1, 0.3, 2.0)
    return ep


class TargetBuilder:
    """Fits calibration factor k and category means on TRAIN episodes only, then applies anywhere."""

    def __init__(self, cfg: EpisodeConfig):
        self.cfg = cfg
        self.k = 1.0
        self.cat_mean: dict[int, float] = {}
        self.global_mean = 1.0

    def _blend(self, ep: pd.DataFrame) -> np.ndarray:
        r = ep.purchases_tot / (ep.purchases_tot + self.cfg.reliability_kappa)
        return r * ep.eps_purchase + (1 - r) * self.k * ep.eps_funnel

    def fit(self, ep_train: pd.DataFrame) -> "TargetBuilder":
        dense = ep_train[ep_train.purchases_tot >= self.cfg.calib_min_purchases]
        if len(dense) >= 20:
            w = dense.dlogp ** 2
            self.k = float((w * dense.eps_purchase * dense.eps_funnel).sum() / (w * dense.eps_funnel ** 2).sum())
            self.k = float(np.clip(self.k, 0.5, 5.0))
        blend = np.clip(self._blend(ep_train), *self.cfg.target_clip)
        w = ep_train.ds_tot
        df = pd.DataFrame({"c": ep_train.category, "y": blend, "w": w})
        self.global_mean = float(np.average(df.y, weights=df.w + 1))
        self.cat_mean = {int(c): float(np.average(g.y, weights=g.w + 1)) for c, g in df.groupby("c")}
        return self

    def transform(self, ep: pd.DataFrame) -> pd.DataFrame:
        ep = ep.copy()
        lo, hi = self.cfg.target_clip
        ep["target_funnel"] = np.clip(self.k * ep.eps_funnel, lo, hi)
        ep["target_purchase"] = np.clip(ep.eps_purchase, lo, hi)
        ep["target_naive"] = np.clip(ep.target_naive, lo, hi)
        blend = np.clip(self._blend(ep), lo, hi)
        ep["target_blend"] = blend
        m = ep.category.map(self.cat_mean).fillna(self.global_mean)
        s = ep.ds_tot / (ep.ds_tot + self.cfg.shrink_tau)
        ep["target"] = np.clip(s * blend + (1 - s) * m, lo, hi)  # final training label
        return ep


def split_products(product_ids, fractions=(0.7, 0.15, 0.15), seed=0) -> dict[str, set]:
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(product_ids))
    rng.shuffle(ids)
    n1 = int(fractions[0] * len(ids))
    n2 = n1 + int(fractions[1] * len(ids))
    return {"train": set(ids[:n1]), "val": set(ids[n1:n2]), "test": set(ids[n2:])}
