import numpy as np

from elasticity.config import PricingConfig
from elasticity.pricing import outcome_ratio, recommend


def test_direction_rules_revenue():
    new, act = recommend([2.0, 0.4, 1.0], [0, 0, 0], [100, 100, 100], [50, 50, 50])
    assert list(act) == ["cut", "raise", "hold"]
    assert np.allclose(new, [90, 110, 100])


def test_guardrails():
    # margin floor: cost 95 -> can't cut below 104.5
    new, act = recommend([3.0], [0], [100], [95])
    assert new[0] >= 95 * 1.1 - 1e-6
    # max step
    new, _ = recommend([0.1], [0], [100], [10], PricingConfig(max_step=0.05))
    assert np.isclose(new[0], 105)


def test_holds_when_direction_uncertain():
    _, act = recommend([1.4], [0.5], [100], [50])  # 1.4 +- 0.5 spans inelastic..elastic
    assert act[0] == "hold"
    _, act = recommend([2.5], [0.3], [100], [50])
    assert act[0] == "cut"


def test_revenue_truth():
    # elastic product: cutting 10% raises revenue; inelastic: raising 10% raises revenue
    assert outcome_ratio(90, 100, 50, 2.0) > 1
    assert outcome_ratio(110, 100, 50, 0.5) > 1
