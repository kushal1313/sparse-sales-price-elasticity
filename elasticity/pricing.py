"""Pricing recommendations with guardrails (Issue 7) and a backtest against TRUE demand.

Revenue objective (constant elasticity):  R(p) ∝ p^(1-eps)
    elastic   (eps > 1.2) -> cut price by one step     (more buyers outweigh the lower price)
    inelastic (eps < 0.8) -> raise price by one step   (buyers stay)
    neutral, or model unsure of the direction (eps ± z*std disagree) -> hold
Profit objective: move toward p* = cost*eps/(eps-1) (Lerner rule), at most one step at a time.
Guardrails: max ±10% per step, never below cost*(1+min_margin).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ELASTIC_MIN, INELASTIC_MAX, PricingConfig


def _raw_move(eps, price, cost, lo, hi, objective):
    if objective == "revenue":
        return np.where(eps > ELASTIC_MIN, lo, np.where(eps < INELASTIC_MAX, hi, price))
    with np.errstate(divide="ignore", invalid="ignore"):
        pstar = np.where(eps > 1.0, cost * eps / (eps - 1.0), np.inf)
    return np.clip(pstar, lo, hi)


def recommend(eps, std, price, cost, cfg: PricingConfig = PricingConfig(), objective: str = "revenue"):
    """Return (new_price, action). Holds when the model is unsure about the DIRECTION of the move:
    i.e. the recommendation at eps - z*std and at eps + z*std point different ways."""
    eps, std = np.asarray(eps, float), np.asarray(std, float)
    price, cost = np.asarray(price, float), np.asarray(cost, float)
    lo, hi = price * (1 - cfg.max_step), price * (1 + cfg.max_step)
    new = _raw_move(eps, price, cost, lo, hi, objective)
    d_lo = np.sign(np.round(_raw_move(np.maximum(eps - cfg.uncertainty_z * std, 0), price, cost, lo, hi, objective) - price, 2))
    d_hi = np.sign(np.round(_raw_move(eps + cfg.uncertainty_z * std, price, cost, lo, hi, objective) - price, 2))
    new = np.where(d_lo != d_hi, price, new)
    new = np.maximum(new, cost * (1 + cfg.min_margin))
    action = np.where(np.isclose(new, price), "hold", np.where(new > price, "raise", "cut"))
    return np.round(new, 2), action


def outcome_ratio(new_price, price, cost, eps_true, objective="revenue"):
    """Objective(new)/Objective(old) under the TRUE constant-elasticity demand."""
    r = new_price / price
    q = r ** (-eps_true)
    if objective == "revenue":
        return r * q
    return (new_price - cost) * q / (price - cost)


def backtest(prod: pd.DataFrame, eps_pred, std_pred, cfg: PricingConfig = PricingConfig(),
             objective: str = "revenue") -> dict:
    """prod needs: base_price, unit_cost, true_elasticity, popularity."""
    p, c, e, pop = (prod[k].to_numpy(float) for k in ("base_price", "unit_cost", "true_elasticity", "popularity"))
    base_val = pop * (p if objective == "revenue" else (p - c))  # weight products by their current value

    def run(ep, sd):
        new, act = recommend(ep, sd, p, c, cfg, objective)
        ratio = outcome_ratio(new, p, c, e, objective)
        moved = act != "hold"
        return {"uplift_pct": 100 * float((base_val * (ratio - 1)).sum() / base_val.sum()),
                "moved_pct": 100 * float(moved.mean()),
                "harmful_pct": 100 * float(((ratio < 1) & moved).sum() / max(moved.sum(), 1))}

    model = run(np.asarray(eps_pred), np.asarray(std_pred))
    oracle = run(e, np.zeros_like(e))
    model["oracle_uplift_pct"] = oracle["uplift_pct"]
    model["oracle_capture_pct"] = 100 * model["uplift_pct"] / oracle["uplift_pct"] if oracle["uplift_pct"] else np.nan
    return model
