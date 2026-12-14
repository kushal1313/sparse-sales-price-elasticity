import numpy as np

from elasticity.config import SimConfig
from elasticity.simulator import simulate


def test_funnel_is_monotonic_and_nonnegative():
    products, panel = simulate(SimConfig(n_products=80, n_days=60, seed=1))
    assert (panel[["views", "carts", "checkouts", "attempts", "purchases"]] >= 0).all().all()
    assert (panel.views >= panel.carts).all()
    assert (panel.carts >= panel.checkouts).all()
    assert (panel.checkouts >= panel.attempts).all()
    assert (panel.attempts >= panel.purchases).all()
    assert products.true_elasticity.between(0.2, 3.5).all()


def test_sparsity_scales_traffic():
    _, dense = simulate(SimConfig(n_products=80, n_days=60, seed=1, sparsity=1.0))
    _, sparse = simulate(SimConfig(n_products=80, n_days=60, seed=1, sparsity=0.1))
    ratio = sparse.views.sum() / dense.views.sum()
    assert 0.05 < ratio < 0.2


def test_products_not_live_before_launch():
    products, panel = simulate(SimConfig(n_products=80, n_days=60, seed=2))
    first = panel.groupby("product_id").day.min()
    assert (first.values == products.set_index("product_id").loc[first.index, "launch_day"].values).all()
