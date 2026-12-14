"""Issues 2, 4, 6: targets are unbiased with enough traffic, and the funnel target helps when sales are sparse."""
import numpy as np

from elasticity.config import EpisodeConfig, SimConfig
from elasticity.episodes import TargetBuilder, add_raw_targets, densify, find_episodes, market_index


def _episodes(**kw):
    from elasticity.simulator import simulate
    cfg = EpisodeConfig()
    products, panel = simulate(SimConfig(n_products=150, n_days=120, seed=4, **kw))
    d, mi = densify(panel), market_index(panel)
    ep = add_raw_targets(find_episodes(d, mi, cfg), cfg)
    ep = TargetBuilder(cfg).fit(ep).transform(ep)
    return ep.merge(products[["product_id", "true_elasticity"]], on="product_id")


def test_purchase_target_unbiased_with_heavy_traffic():
    ep = _episodes(sparsity=100, daily_shock_shape=1e6)
    bias = np.median(ep.eps_purchase - ep.true_elasticity)
    assert abs(bias) < 0.15
    assert np.corrcoef(ep.eps_purchase, ep.true_elasticity)[0, 1] > 0.5


def test_final_target_beats_sales_only_when_sparse():
    ep = _episodes(sparsity=0.1)
    mae = lambda c: np.abs(ep[c] - ep.true_elasticity).mean()
    assert mae("target") < mae("target_naive")


def test_market_index_not_inflated_by_launches():
    from elasticity.simulator import simulate
    _, panel = simulate(SimConfig(n_products=150, n_days=120, seed=5, festival_windows=(), launch_fraction=0.6))
    mi = market_index(panel)
    assert abs(mi[:30].mean() - mi[-30:].mean()) < 0.1  # no artificial upward trend
