"""Conventional baselines the Transformer is compared against."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from ..config import EpisodeConfig


class CategoryMean:
    """Predict the average training label of the product's category (no product-level learning)."""
    name = "category_mean"

    def fit(self, flat: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None, **_):
        df = pd.DataFrame({"c": flat["category"].to_numpy(), "y": y, "w": 1.0 if w is None else w})
        self.means = {c: float(np.average(g.y, weights=g.w)) for c, g in df.groupby("c")}
        self.global_mean = float(np.average(df.y, weights=df.w))
        return self

    def predict(self, flat: pd.DataFrame) -> np.ndarray:
        return flat["category"].map(self.means).fillna(self.global_mean).to_numpy(float)


class OLSSales:
    """Classic econometric approach: per-product log-log regression of SALES on price over the
    product's own history (market-normalised). No pooling across products, so it breaks when
    sales are sparse - exactly the failure mode the project targets. Falls back to category mean
    when the product has no price variation yet."""
    name = "ols_sales"

    def __init__(self, cfg: EpisodeConfig | None = None):
        self.clip = (cfg or EpisodeConfig()).target_clip
        self.fallback = CategoryMean()

    def fit(self, flat, y, w=None, **_):
        self.fallback.fit(flat, y, w)
        return self

    def predict(self, flat):
        e = flat["hist_eps_purchases"].to_numpy(float)
        fb = self.fallback.predict(flat)
        return np.clip(np.where(np.isfinite(e), e, fb), *self.clip)


class XGBoostModel:
    """Gradient-boosted trees on history aggregates (incl. history funnel elasticities)."""
    name = "xgboost"

    def __init__(self, seed: int = 0, clip=(0.0, 4.0)):
        self.clip = clip
        self.model = xgb.XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03, subsample=0.8,
                                      colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                                      objective="reg:pseudohubererror", huber_slope=0.5,
                                      early_stopping_rounds=40, random_state=seed, n_jobs=2)

    def _x(self, flat):
        x = flat.copy()
        x["category"] = x["category"].astype("category")
        return x

    def fit(self, flat, y, w=None, val=None, **_):
        self.cols = list(flat.columns)
        self.cats = sorted(flat["category"].unique())
        xf = self._x(flat)
        xf["category"] = pd.Categorical(flat["category"], categories=self.cats)
        ev = None
        if val is not None:
            vf = self._x(val[0][self.cols])
            vf["category"] = pd.Categorical(val[0]["category"], categories=self.cats)
            ev = [(vf, val[1])]
        # start boosting from the label mean: with pseudo-Huber loss and the default base score,
        # early stopping can halt at round 0 and return a constant (seen at 5% traffic)
        self.model.set_params(enable_categorical=True, tree_method="hist",
                              base_score=float(np.average(y, weights=w)))
        self.model.fit(xf, y, sample_weight=w, eval_set=ev, verbose=False)
        return self

    def predict(self, flat):
        xf = self._x(flat[self.cols])
        xf["category"] = pd.Categorical(flat["category"], categories=self.cats)
        return np.clip(self.model.predict(xf), *self.clip)
