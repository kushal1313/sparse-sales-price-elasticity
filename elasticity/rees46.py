"""Real-data path: REES46 e-commerce clickstream (Kaggle: mkechinov/ecommerce-behavior-data-from-multi-category-store).

Raw columns: event_time, event_type (view|cart|remove_from_cart|purchase), product_id, category_id,
category_code, brand, price, user_id, user_session.

REES46 has NO checkout or payment events, so those columns are 0 and `has_checkout_signals = 0`.
The models receive that flag and learn to work with or without the lower-funnel signals.

Download (needs a Kaggle API token):
    kaggle datasets download -d mkechinov/ecommerce-behavior-data-from-multi-category-store -p data/
    unzip data/ecommerce-behavior-data-from-multi-category-store.zip -d data/rees46
Use one month (e.g. 2019-Nov.csv, ~9 GB). DuckDB streams it; no need to load into RAM.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import SimConfig


def load_panel(csv_path: str | Path, category_prefix: str | None = "electronics",
               min_active_days: int = 20, max_products: int | None = 5000,
               n_categories: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate raw events into the same product-day panel schema the simulator produces."""
    where = f"WHERE category_code LIKE '{category_prefix}%'" if category_prefix else ""
    q = f"""
    WITH ev AS (
        SELECT product_id,
               CAST(event_time AS DATE) AS d,
               event_type, price,
               COALESCE(split_part(category_code, '.', 2), split_part(category_code, '.', 1), 'other') AS cat
        FROM read_csv_auto('{Path(csv_path).as_posix()}', header=true)
        {where}
    )
    SELECT product_id, d,
           median(price) AS price,
           count(*) FILTER (WHERE event_type = 'view') AS views,
           count(*) FILTER (WHERE event_type = 'cart') AS carts,
           count(*) FILTER (WHERE event_type = 'remove_from_cart') AS removes,
           count(*) FILTER (WHERE event_type = 'purchase') AS purchases,
           any_value(cat) AS cat
    FROM ev GROUP BY product_id, d
    """
    df = duckdb.sql(q).df()
    df["day"] = (pd.to_datetime(df["d"]) - pd.to_datetime(df["d"]).min()).dt.days
    active = df.groupby("product_id")["day"].nunique()
    keep = active[active >= min_active_days].index
    df = df[df.product_id.isin(keep)]
    if max_products and df.product_id.nunique() > max_products:
        top = df.groupby("product_id")["views"].sum().nlargest(max_products).index
        df = df[df.product_id.isin(top)]

    # compact category ids: top (n_categories-1) categories + "other"
    top_cats = df.groupby("cat")["views"].sum().nlargest(n_categories - 1).index
    df["cat"] = np.where(df["cat"].isin(top_cats), df["cat"], "other")
    cat_map = {c: i for i, c in enumerate(sorted(df["cat"].unique()))}
    df["category"] = df["cat"].map(cat_map)
    pid_map = {p: i for i, p in enumerate(sorted(df.product_id.unique()))}
    df["raw_product_id"] = df["product_id"]
    df["product_id"] = df["product_id"].map(pid_map)

    # festival proxy: days whose total traffic is > 1.5x the median day (e.g. sale events)
    daily = df.groupby("day")["views"].sum()
    fest_days = set(daily[daily > 1.5 * daily.median()].index)
    df["festival"] = df["day"].isin(fest_days).astype(int)
    df["checkouts"] = 0
    df["attempts"] = 0
    df["has_checkout_signals"] = 0

    panel = df[["product_id", "day", "price", "views", "carts", "removes", "checkouts", "attempts",
                "purchases", "festival", "has_checkout_signals", "category"]].sort_values(["product_id", "day"])
    first = df.groupby("product_id").agg(category=("category", "first"), base_price=("price", "median"),
                                         launch_day=("day", "min"), raw_product_id=("raw_product_id", "first"))
    products = first.reset_index()
    products["unit_cost"] = products["base_price"] * 0.6  # assumption: 40% gross margin (state in report)
    products["true_elasticity"] = np.nan  # unknown in real data
    products["category_name"] = products["category"].map({v: k for k, v in cat_map.items()})
    return products, panel.reset_index(drop=True)


def calibrate(panel: pd.DataFrame, base: SimConfig | None = None) -> SimConfig:
    """Fit simulator traffic, funnel and pricing-behaviour parameters to real REES46 aggregates."""
    cfg = base or SimConfig()
    per_prod = panel.groupby("product_id").agg(views=("views", "mean"), carts=("carts", "sum"),
                                               v=("views", "sum"), purchases=("purchases", "sum"))
    lv = np.log(per_prod["views"].clip(lower=0.05))
    cfg.views_median = float(np.exp(lv.median()))
    cfg.views_sigma = float(lv.std())
    tot_v, tot_c, tot_p = panel["views"].sum(), panel["carts"].sum(), panel["purchases"].sum()
    cfg.view_to_cart = float(tot_c / max(tot_v, 1))
    cart_to_purchase = float(tot_p / max(tot_c, 1))
    # REES46 has no checkout/payment events: split observed cart->purchase into the three lower stages
    # keeping the default ratios between them (documented assumption).
    default = cfg.cart_to_checkout * cfg.checkout_to_attempt * cfg.attempt_success
    scale = (cart_to_purchase / default) ** (1 / 3)
    cfg.cart_to_checkout = float(min(0.95, cfg.cart_to_checkout * scale))
    cfg.checkout_to_attempt = float(min(0.95, cfg.checkout_to_attempt * scale))
    cfg.attempt_success = float(min(0.98, cfg.attempt_success * scale))

    p = panel.sort_values(["product_id", "day"])
    dlogp = np.log(p["price"]).groupby(p["product_id"]).diff().abs()
    changes = dlogp[dlogp > 0.03]
    if len(changes) > 20:
        days_per_change = panel["day"].nunique() * panel["product_id"].nunique() / len(changes)
        lo = int(max(2, days_per_change * 0.5))
        cfg.price_change_every = (lo, int(max(lo + 2, days_per_change * 1.5)))
        q = np.expm1(changes.quantile([0.2, 0.8]).values)
        cfg.price_change_size = (float(max(0.03, q[0])), float(min(0.5, q[1])))
    return cfg
