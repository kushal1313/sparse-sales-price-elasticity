"""Behavioural funnel simulator with KNOWN ground-truth price elasticities.

Fixes Issue 1 (checkout / payment signals missing from public data) and Issue 2 (no answer key):
every product gets a true elasticity, and shoppers move through
view -> cart -> checkout -> payment attempt -> purchase with price-dependent conversion.

Demand model (constant elasticity, split across funnel stages):
    E[purchases | price p] ∝ (p / p_ref) ** (-eps)
Each stage s carries a share w_s of eps (sum w_s = 1), so upper-funnel signals are dense
but *partial* views of the same price sensitivity.

Festivals lift demand AND trigger discounts, so naive estimates are confounded (Issue 6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SimConfig

WEEKDAY_PROFILE = np.array([0.95, 0.92, 0.95, 1.0, 1.08, 1.15, 0.95])


def _price_paths(cfg: SimConfig, rng: np.random.Generator, base_price: np.ndarray) -> np.ndarray:
    n, T = cfg.n_products, cfg.n_days
    prices = np.empty((n, T))
    fest = np.zeros(T, dtype=bool)
    for a, b in cfg.festival_windows:
        fest[a:b] = True
    for i in range(n):
        level = base_price[i] * rng.uniform(0.9, 1.1)
        next_change = rng.integers(*cfg.price_change_every)
        fest_discount = rng.random() < cfg.festival_discount_prob
        disc = rng.uniform(*cfg.festival_discount)
        for t in range(T):
            if t == next_change:
                step = rng.uniform(*cfg.price_change_size) * rng.choice([-1, 1])
                level = float(np.clip(level * (1 + step), 0.6 * base_price[i], 1.5 * base_price[i]))
                next_change = t + rng.integers(*cfg.price_change_every)
            p = level * (1 - disc) if (fest[t] and fest_discount) else level
            prices[i, t] = round(p, 2)
    return prices


def simulate(cfg: SimConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (products, panel). panel has one row per live product-day."""
    rng = np.random.default_rng(cfg.seed)
    n, T, K = cfg.n_products, cfg.n_days, cfg.n_categories

    # --- products ---------------------------------------------------------------------------
    cat_eps = np.linspace(*cfg.category_elasticity_range, K)
    rng.shuffle(cat_eps)
    cat_price = np.exp(rng.uniform(np.log(200), np.log(5000), K))  # INR
    category = rng.integers(0, K, n)
    true_eps = np.clip(cat_eps[category] + rng.normal(0, cfg.product_elasticity_sd, n), 0.2, 3.5)
    base_price = np.round(cat_price[category] * np.exp(rng.normal(0, 0.4, n)), 2)
    unit_cost = np.round(base_price * rng.uniform(0.45, 0.7, n), 2)
    popularity = cfg.views_median * np.exp(rng.normal(0, cfg.views_sigma, n))
    launch = np.where(rng.random(n) < cfg.launch_fraction, rng.integers(10, T - 45, n), 0)
    w = rng.dirichlet(np.array(cfg.stage_weights) * cfg.stage_weight_concentration, n)  # (n,4)

    products = pd.DataFrame({
        "product_id": np.arange(n), "category": category, "base_price": base_price,
        "unit_cost": unit_cost, "true_elasticity": true_eps, "popularity": popularity,
        "launch_day": launch,
    })

    # --- daily funnel -----------------------------------------------------------------------
    prices = _price_paths(cfg, rng, base_price)
    fest = np.zeros(T, dtype=bool)
    for a, b in cfg.festival_windows:
        fest[a:b] = True

    rows = []
    for t in range(T):
        live = launch <= t
        rel = prices[:, t] / base_price
        demand = (popularity * cfg.sparsity * WEEKDAY_PROFILE[t % 7]
                  * (cfg.festival_lift if fest[t] else 1.0) * rng.gamma(cfg.daily_shock_shape, 1 / cfg.daily_shock_shape, n))
        views = rng.poisson(demand * rel ** (-true_eps * w[:, 0]))
        p_cart = np.clip(cfg.view_to_cart * rel ** (-true_eps * w[:, 1]), 0, 0.95)
        carts = rng.binomial(views, p_cart)
        p_chk = np.clip(cfg.cart_to_checkout * rel ** (-true_eps * w[:, 2]), 0, 0.95)
        checkouts = rng.binomial(carts, p_chk)
        removes = rng.binomial(carts - checkouts, cfg.cart_remove_rate)
        p_att = np.clip(cfg.checkout_to_attempt * rel ** (-true_eps * w[:, 3]), 0, 0.95)
        attempts = rng.binomial(checkouts, p_att)
        purchases = rng.binomial(attempts, cfg.attempt_success)
        rows.append(pd.DataFrame({
            "product_id": np.arange(n)[live], "day": t, "price": prices[live, t],
            "views": views[live], "carts": carts[live], "removes": removes[live],
            "checkouts": checkouts[live], "attempts": attempts[live], "purchases": purchases[live],
            "festival": int(fest[t]),
        }))
    panel = pd.concat(rows, ignore_index=True)
    panel["has_checkout_signals"] = 1
    panel = panel.merge(products[["product_id", "category"]], on="product_id")
    return products, panel.sort_values(["product_id", "day"]).reset_index(drop=True)
