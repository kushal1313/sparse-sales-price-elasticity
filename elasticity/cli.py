"""Command line entry point.

    python -m elasticity.cli simulate   --sparsity 0.1          # write a simulated dataset to data/
    python -m elasticity.cli sweep      [--quick]               # full experiment (all sparsity levels)
    python -m elasticity.cli report                              # charts + markdown tables from results
    python -m elasticity.cli rees46     --csv data/rees46/2019-Nov.csv   # real-data run (+ calibration)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np

from .config import ARTIFACTS, DATA, ExperimentConfig, SimConfig, TrainConfig


def main(argv=None):
    ap = argparse.ArgumentParser(prog="elasticity")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate"); s.add_argument("--sparsity", type=float, default=1.0)
    s.add_argument("--config", type=str, default=None)
    w = sub.add_parser("sweep"); w.add_argument("--quick", action="store_true", help="small, fast run (CI / laptop check)")
    w.add_argument("--config", type=str, default=None, help="SimConfig JSON (e.g. calibrated from REES46)")
    sub.add_parser("report")
    r = sub.add_parser("rees46"); r.add_argument("--csv", required=True)
    r.add_argument("--category", default="electronics"); r.add_argument("--max-products", type=int, default=5000)
    a = ap.parse_args(argv)

    if a.cmd == "simulate":
        from .simulator import simulate
        cfg = SimConfig.from_json(a.config, sparsity=a.sparsity) if a.config else SimConfig(sparsity=a.sparsity)
        products, panel = simulate(cfg)
        DATA.mkdir(exist_ok=True)
        products.to_parquet(DATA / f"sim_products_s{a.sparsity}.parquet")
        panel.to_parquet(DATA / f"sim_panel_s{a.sparsity}.parquet")
        print(f"wrote {len(products)} products, {len(panel)} product-days to {DATA}")

    elif a.cmd == "sweep":
        from .experiment import run_sweep
        e = ExperimentConfig()
        if a.config:
            e = replace(e, sim=SimConfig.from_json(a.config))
        if a.quick:
            e = replace(e, sparsity_levels=(1.0, 0.1), sim=replace(e.sim, n_products=400, n_days=120),
                        train=replace(e.train, epochs=2, mc_samples=3))
        # quick runs write to their own folder so they never overwrite the full results used by the paper
        out = ARTIFACTS.parent / "artifacts_quick" if a.quick else ARTIFACTS
        run_sweep(e, out=out, demo_sparsity=0.1)
        from .report import make_report
        make_report(out)
        print(f"results -> {out}")

    elif a.cmd == "report":
        from .report import make_report
        make_report()

    elif a.cmd == "rees46":
        from .rees46 import calibrate, load_panel
        from .experiment import prepare, run_level
        products, panel = load_panel(a.csv, a.category, max_products=a.max_products)
        cfg = calibrate(panel)
        (ARTIFACTS / "results").mkdir(parents=True, exist_ok=True)
        cfg.to_json(ARTIFACTS / "results" / "sim_config_calibrated_rees46.json")
        print("calibrated simulator config ->", ARTIFACTS / "results" / "sim_config_calibrated_rees46.json")
        # real data has no ground truth: train on real episode targets, report label-based metrics
        e = ExperimentConfig(models=("category_mean", "ols_sales", "xgboost", "gru", "transformer"))
        d = prepare(e, products, panel)
        te = d["ds"]["test"]
        print(f"REES46 episodes: {len(d['episodes'])} (test {len(te.seqs)}); funnel calibration k={d['target_builder'].k:.2f}")
        from .evaluate import metrics  # noqa
        out = {}
        tr, va = d["ds"]["train"], d["ds"]["val"]
        from .models.baselines import CategoryMean, OLSSales, XGBoostModel
        from .train import SeqTrainer
        y = te.meta.target.to_numpy()
        for name, m in [("category_mean", CategoryMean()), ("ols_sales", OLSSales()), ("xgboost", XGBoostModel())]:
            m.fit(tr.flat, tr.meta.target, tr.meta.sample_weight, val=(va.flat, va.meta.target))
            out[name] = float(np.abs(m.predict(te.flat) - y).mean())
        for name in ("gru", "transformer"):
            t = SeqTrainer(name, d["n_cat"], TrainConfig()).fit(tr, tr.meta.target, tr.meta.sample_weight,
                                                                 va, va.meta.target, va.meta.sample_weight)
            out[name] = float(np.abs(t.predict(te)[0] - y).mean())
            t.save(ARTIFACTS / "models" / "rees46" / name)
        (ARTIFACTS / "results" / "rees46_label_mae.json").write_text(json.dumps(out, indent=2))
        print("MAE vs held-out episode targets (no ground truth in real data):", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
