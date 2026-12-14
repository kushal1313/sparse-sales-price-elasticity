"""Issue 3: the model must never see the response it is asked to predict."""
import numpy as np

from elasticity.config import EpisodeConfig, SimConfig
from elasticity.episodes import add_raw_targets, densify, find_episodes, market_index, split_products
from elasticity.features import build_flat, build_sequence
from elasticity.simulator import simulate


def _setup():
    cfg = EpisodeConfig()
    products, panel = simulate(SimConfig(n_products=60, n_days=90, seed=3))
    dense, mi = densify(panel), market_index(panel)
    ep = add_raw_targets(find_episodes(dense, mi, cfg), cfg)
    return cfg, products, dense, mi, ep


def test_inputs_unchanged_when_future_is_changed():
    cfg, _, dense, mi, ep = _setup()
    for row in ep.head(40).itertuples():
        a = dense[row.product_id]
        before_seq = build_sequence(a, mi, row.t0_idx, cfg)
        before_flat = build_flat(a, mi, row.t0_idx)
        b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        for k in ("views", "carts", "checkouts", "attempts", "purchases", "price"):
            b[k][row.t0_idx:] = b[k][row.t0_idx:] * 7 + 3  # scramble the future (the target window)
        assert np.allclose(before_seq, build_sequence(b, mi, row.t0_idx, cfg))
        after_flat = build_flat(b, mi, row.t0_idx)
        for k, v in before_flat.items():
            assert (np.isnan(v) and np.isnan(after_flat[k])) or v == after_flat[k], k


def test_history_ends_before_change_day():
    cfg, _, dense, mi, ep = _setup()
    for row in ep.head(40).itertuples():
        s = build_sequence(dense[row.product_id], mi, row.t0_idx, cfg)
        days_before = s[:, -2] * 60  # 'days_before' feature
        assert (days_before >= 1 - 1e-6).all()


def test_split_is_by_product_and_disjoint():
    sp = split_products(range(1000))
    assert not (sp["train"] & sp["val"]) and not (sp["train"] & sp["test"]) and not (sp["val"] & sp["test"])
    assert len(sp["train"] | sp["val"] | sp["test"]) == 1000
