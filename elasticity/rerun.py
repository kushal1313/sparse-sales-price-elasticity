"""Re-run selected models at given sparsity levels and merge into existing results (used after a fix)."""
from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from .config import ARTIFACTS, ExperimentConfig
from .experiment import run_level


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--levels", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1, 0.05])
    a = ap.parse_args(argv)
    res = ARTIFACTS / "results"
    m, p = pd.read_csv(res / "metrics.csv"), pd.read_csv(res / "pricing.csv")
    base = ExperimentConfig()
    for s in a.levels:
        cfg = replace(base, sim=replace(base.sim, sparsity=s), models=tuple(a.models))
        r = run_level(cfg, ARTIFACTS)
        m = pd.concat([m[~((m.sparsity == s) & m.model.isin(a.models))], pd.DataFrame(r["metrics"])])
        p = pd.concat([p[~((p.sparsity == s) & p.model.isin(a.models))], pd.DataFrame(r["pricing"])])
        f = res / f"preds_s{s}.parquet"
        old = pd.read_parquet(f)
        for k in a.models:
            for col in (f"pred_{k}", f"std_{k}"):
                assert (old.product_id.values == r["preds"].product_id.values).all()
                old[col] = r["preds"][col].values
        old.to_parquet(f)
    m.to_csv(res / "metrics.csv", index=False)
    p.to_csv(res / "pricing.csv", index=False)


if __name__ == "__main__":
    main()
