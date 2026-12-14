"""Robustness: retrain the neural models with extra random seeds (same data) so the paper can report
mean ± sd and paired significance tests instead of a single lucky/unlucky run.

    python -m elasticity.seeds --levels 1.0 0.25 0.05 --seeds 11 23
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import ARTIFACTS, ExperimentConfig
from .experiment import prepare, run_level


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=float, nargs="+", default=[1.0, 0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 23])
    ap.add_argument("--models", nargs="+", default=["lstm", "gru", "transformer"])
    a = ap.parse_args(argv)
    out = ARTIFACTS / "results"
    rows = []
    base = ExperimentConfig()
    for s in a.levels:
        cfg = replace(base, sim=replace(base.sim, sparsity=s), models=tuple(a.models))
        data = prepare(cfg)
        for seed in a.seeds:
            c = replace(cfg, train=replace(cfg.train, seed=seed))
            r = run_level(c, ARTIFACTS, data=data, log=lambda m: print(m, flush=True))
            for m in r["metrics"]:
                rows.append({**m, "seed": seed})
            r["preds"].to_parquet(out / f"preds_s{s}_seed{seed}.parquet")
            pd.DataFrame(rows).to_csv(out / "seeds.csv", index=False)
    print("SEEDS_DONE", flush=True)


if __name__ == "__main__":
    main()
