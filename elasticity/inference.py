"""Shared inference layer used by the API and the dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS, CLASS_NAMES, EpisodeConfig, PricingConfig, elasticity_class
from .episodes import COUNT_COLS, densify
from .features import Dataset, build_flat, build_sequence
from .pricing import recommend
from .train import SeqTrainer


def find_demo_model(root: Path = ARTIFACTS) -> Path:
    meta = json.loads((root / "demo" / "meta.json").read_text())
    return root / "models" / f"s{meta['sparsity']}" / "transformer"


class Predictor:
    def __init__(self, model_dir: Path | None = None, demo_dir: Path = ARTIFACTS / "demo", mc: int = 30):
        self.trainer = SeqTrainer.load(model_dir or find_demo_model())
        self.ecfg = EpisodeConfig()
        self.mc = mc
        self.products = pd.read_parquet(demo_dir / "products.parquet") if (demo_dir / "products.parquet").exists() else None
        self.panel = pd.read_parquet(demo_dir / "panel.parquet") if (demo_dir / "panel.parquet").exists() else None
        self.mi = np.load(demo_dir / "market_index.npy") if (demo_dir / "market_index.npy").exists() else None
        self._dense = None

    @property
    def dense(self):
        if self._dense is None and self.panel is not None:
            self._dense = densify(self.panel)
        return self._dense

    def _predict(self, a: dict, mi: np.ndarray, category: int, cost: float | None, pricing=PricingConfig()) -> dict:
        t0 = len(a["day"])
        seq = build_sequence(a, mi, t0, self.ecfg)
        ds = Dataset([seq], np.array([[np.log(a["price"][-1]), np.log1p(len(seq)), np.log1p(t0)]], np.float32),
                     np.array([category]), pd.DataFrame([build_flat(a, mi, t0)]), pd.DataFrame())
        import torch
        torch.manual_seed(0)  # reproducible MC-dropout interval: same input -> same output
        mu, sd, pr = self.trainer.predict(ds, mc=self.mc)
        price = float(a["price"][-1])
        cost = float(cost if cost is not None else price * 0.6)
        new_price, action = recommend(mu, sd, [price], [cost], pricing, "revenue")
        attn = self.trainer.attention(ds, 0)
        return {
            "elasticity": float(mu[0]), "std": float(sd[0]),
            "interval90": [float(max(mu[0] - 1.645 * sd[0], 0)), float(mu[0] + 1.645 * sd[0])],
            "class": CLASS_NAMES[int(elasticity_class(mu[0]))],
            "class_probs": dict(zip(CLASS_NAMES, map(float, pr[0]))),
            "current_price": price, "unit_cost": cost,
            "recommended_price": float(new_price[0]), "action": str(action[0]),
            "history_steps": int(len(seq)),
            "attention": attn.tolist(), "attention_days_before": (seq[:, -2] * 60).round().astype(int).tolist(),
        }

    def predict_product(self, product_id: int) -> dict:
        a = self.dense[product_id]
        p = self.products.set_index("product_id").loc[product_id]
        out = self._predict(a, self.mi, int(p.category), float(p.unit_cost))
        out["product_id"] = int(product_id)
        out["category"] = int(p.category)
        if "true_elasticity" in p and pd.notna(p.true_elasticity):
            out["true_elasticity_simulated"] = float(p.true_elasticity)
        return out

    def predict_history(self, history: list[dict], category: int, unit_cost: float | None = None,
                        has_checkout_signals: bool = True) -> dict:
        """history: daily records with day, price and funnel counts (missing counts = 0)."""
        df = pd.DataFrame(history).sort_values("day")
        df["day"] = df["day"] - df["day"].min()
        for c in COUNT_COLS + ["festival"]:
            if c not in df:
                df[c] = 0
        df["has_checkout_signals"] = int(has_checkout_signals)
        df["category"] = category
        df["product_id"] = 0
        a = densify(df)[0]
        mi = np.ones(int(df["day"].max()) + 1)  # no market data for an ad-hoc request: neutral index
        return self._predict(a, mi, category, unit_cost)
