"""REES46 loader on a tiny synthetic file in the real Kaggle schema (no download needed)."""
import numpy as np
import pandas as pd

from elasticity.rees46 import calibrate, load_panel


def test_load_and_calibrate(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(30):
        base = rng.uniform(100, 900)
        for d in range(40):
            price = base * (0.9 if (d // 10) % 2 else 1.0)
            for _ in range(rng.poisson(8)):
                et = rng.choice(["view", "cart", "remove_from_cart", "purchase"], p=[0.85, 0.08, 0.04, 0.03])
                rows.append((f"2019-11-{1 + d % 30:02d} 10:00:00 UTC" if d < 30 else f"2019-12-{d - 29:02d} 10:00:00 UTC",
                             et, 1000 + pid, 7, "electronics.smartphone" if pid % 2 else "electronics.audio.headphone",
                             "brand", round(price, 2), 1, "s"))
    df = pd.DataFrame(rows, columns=["event_time", "event_type", "product_id", "category_id", "category_code",
                                     "brand", "price", "user_id", "user_session"])
    path = tmp_path / "sample.csv"
    df.to_csv(path, index=False)
    products, panel = load_panel(path, min_active_days=10)
    assert {"views", "carts", "purchases", "has_checkout_signals", "category"} <= set(panel.columns)
    assert (panel.has_checkout_signals == 0).all()
    assert products.true_elasticity.isna().all()
    cfg = calibrate(panel)
    assert 0 < cfg.view_to_cart < 0.5
