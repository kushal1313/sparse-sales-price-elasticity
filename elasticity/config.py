"""Central configuration. Every experiment knob lives here so runs are reproducible."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"

# Elasticity class cut-offs on |elasticity| (Issue 5: explicit definition of "neutral").
INELASTIC_MAX = 0.8
ELASTIC_MIN = 1.2
CLASS_NAMES = ["inelastic", "neutral", "elastic"]

# Funnel weights for the behavioural demand score (Issue 4).
DEMAND_SCORE_WEIGHTS = {"views": 1.0, "carts": 3.0, "checkouts": 6.0, "purchases": 10.0}


@dataclass
class SimConfig:
    """Behavioural funnel simulator. Defaults are overwritten by `calibrate` on REES46."""

    n_products: int = 2000
    n_categories: int = 8
    n_days: int = 150
    seed: int = 42
    sparsity: float = 1.0  # traffic multiplier: 1.0 = dense, 0.05 = very sparse

    # popularity (expected daily views at reference price), log-normal across products
    views_median: float = 30.0
    views_sigma: float = 1.2

    # funnel conversion rates at reference price
    view_to_cart: float = 0.08
    cart_to_checkout: float = 0.45
    checkout_to_attempt: float = 0.75
    attempt_success: float = 0.88  # payment success (price independent: failures = noise)
    cart_remove_rate: float = 0.5

    # how a product's purchase elasticity is split across funnel stages
    # (views, cart, checkout, payment attempt); per-product Dirichlet noise around this
    stage_weights: tuple = (0.25, 0.35, 0.2, 0.2)
    stage_weight_concentration: float = 20.0

    # elasticity magnitudes per category span this range; product noise sd
    category_elasticity_range: tuple = (0.5, 2.2)
    product_elasticity_sd: float = 0.45
    daily_shock_shape: float = 25.0  # gamma shape of day-level demand shocks (sd = 1/sqrt(shape) = 20%)

    # pricing behaviour of the shop
    price_change_every: tuple = (8, 20)  # days between price changes
    price_change_size: tuple = (0.05, 0.25)  # |relative change|
    festival_windows: tuple = ((40, 46), (100, 106))
    festival_lift: float = 1.8  # demand multiplier during festivals (confounder, Issue 6)
    festival_discount_prob: float = 0.7
    festival_discount: tuple = (0.10, 0.30)
    launch_fraction: float = 0.3  # share of products launched mid-period ("new products")

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path, **overrides) -> "SimConfig":
        raw = json.loads(Path(path).read_text())
        raw = {k: tuple(map(tuple, v)) if k == "festival_windows" else (tuple(v) if isinstance(v, list) else v)
               for k, v in raw.items()}
        raw.update(overrides)
        return cls(**raw)


@dataclass
class EpisodeConfig:
    window: int = 14  # days before / after a price change
    min_abs_dlogp: float = 0.03  # ignore tiny price moves
    min_segment: int = 5  # min days at constant price on each side of a change
    max_history: int = 48  # max event-days fed to sequence models
    pseudo_count: float = 0.5  # smoothing for zero counts
    reliability_kappa: float = 20.0  # purchases needed before trusting purchase-based target
    shrink_tau: float = 150.0  # demand-score volume needed before trusting product over category
    calib_min_purchases: int = 30  # dense episodes used to calibrate funnel -> purchase elasticity
    target_clip: tuple = (0.0, 4.0)


@dataclass
class TrainConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ff_dim: int = 128
    dropout: float = 0.1
    rnn_hidden: int = 64
    batch_size: int = 384
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 14
    patience: int = 4
    cls_loss_weight: float = 0.3
    mc_samples: int = 15
    seed: int = 7
    threads: int = 2


@dataclass
class PricingConfig:
    max_step: float = 0.10  # never move price more than 10% at once
    min_margin: float = 0.10  # never price below cost * (1 + min_margin)
    uncertainty_z: float = 1.0  # hold if |eps-1| < z * std


@dataclass
class ExperimentConfig:
    sparsity_levels: tuple = (1.0, 0.5, 0.25, 0.1, 0.05)
    models: tuple = ("category_mean", "ols_sales", "xgboost", "lstm", "gru", "transformer", "transformer_pt")
    split: tuple = (0.7, 0.15, 0.15)
    sim: SimConfig = field(default_factory=SimConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)


def elasticity_class(eps):
    """Map |elasticity| to 0=inelastic, 1=neutral, 2=elastic. Works on scalars and numpy arrays."""
    import numpy as np

    e = np.abs(np.asarray(eps, dtype=float))
    return np.where(e < INELASTIC_MAX, 0, np.where(e > ELASTIC_MIN, 2, 1))
