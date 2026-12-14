"""End-to-end experiment: simulate -> episodes/targets -> features -> train all models -> evaluate
against TRUE elasticity -> pricing backtest. Repeated across sparsity levels (the sparsity study)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS, ExperimentConfig
from .episodes import TargetBuilder, add_raw_targets, densify, find_episodes, market_index, split_products
from .evaluate import metrics
from .features import build_dataset
from .models.baselines import CategoryMean, OLSSales, XGBoostModel
from .pricing import backtest
from .simulator import simulate
from .train import SeqTrainer

TARGET_VARIANTS = ["target_naive", "target_purchase", "target_funnel", "target_blend", "target"]


def prepare(ecfg: ExperimentConfig, products=None, panel=None) -> dict:
    if panel is None:
        products, panel = simulate(ecfg.sim)
    dense, mi = densify(panel), market_index(panel)
    ep = add_raw_targets(find_episodes(dense, mi, ecfg.episode), ecfg.episode)
    splits = split_products(products.product_id, ecfg.split, seed=ecfg.sim.seed)
    ep["split"] = np.select([ep.product_id.isin(splits["train"]), ep.product_id.isin(splits["val"])],
                            ["train", "val"], "test")
    tb = TargetBuilder(ecfg.episode).fit(ep[ep.split == "train"])
    ep = tb.transform(ep).merge(products[["product_id", "true_elasticity", "popularity"]], on="product_id")
    ds = {s: build_dataset(ep[ep.split == s].reset_index(drop=True), dense, mi, ecfg.episode)
          for s in ("train", "val", "test")}
    return {"products": products, "panel": panel, "dense": dense, "mi": mi, "episodes": ep,
            "ds": ds, "target_builder": tb, "n_cat": int(products.category.max()) + 1}


def _target_quality(ep: pd.DataFrame, sparsity: float) -> list[dict]:
    rows = []
    for c in TARGET_VARIANTS:
        e = ep[c] - ep.true_elasticity
        rows.append({"sparsity": sparsity, "target": c, "mae": float(e.abs().mean()),
                     "corr": float(np.corrcoef(ep[c], ep.true_elasticity)[0, 1])})
    return rows


def pretrain_transformer(ecfg: ExperimentConfig, out: Path, log=print) -> Path:
    """Pretrain on a separate DENSE catalog (popular products), later fine-tuned on sparse data."""
    path = out / "models" / "pretrained_transformer"
    if (path / "model.pt").exists():
        return path
    cfg = replace(ecfg, sim=replace(ecfg.sim, seed=ecfg.sim.seed + 1000, sparsity=1.0))
    d = prepare(cfg)
    tr, va = d["ds"]["train"], d["ds"]["val"]
    t = SeqTrainer("transformer", d["n_cat"], ecfg.train)
    t.fit(tr, tr.meta.target, tr.meta.sample_weight, va, va.meta.target, va.meta.sample_weight, log=log)
    t.save(path)
    return path


def run_level(ecfg: ExperimentConfig, out: Path, pretrained: Path | None = None, save_models=False,
              log=print, data: dict | None = None) -> dict:
    s = ecfg.sim.sparsity
    t0 = time.time()
    d = data or prepare(ecfg)
    tr, va, te = d["ds"]["train"], d["ds"]["val"], d["ds"]["test"]
    ytr, wtr, yva, wva = tr.meta.target, tr.meta.sample_weight, va.meta.target, va.meta.sample_weight
    true, label = te.meta.true_elasticity.to_numpy(), te.meta.target.to_numpy()
    log(f"[s={s}] episodes train/val/test = {len(tr.seqs)}/{len(va.seqs)}/{len(te.seqs)}  "
        f"purchases/day={d['panel'].purchases.mean():.2f}  k={d['target_builder'].k:.2f}")

    preds = te.meta[["product_id", "category", "t0_day", "target", "true_elasticity", "popularity"]].copy()
    # history sales available to the model: proxy for "how sparse is this product"
    preds["hist_purchases"] = te.flat["rate_purchases"].to_numpy() * te.flat["hist_len"].to_numpy()
    rows, timing = [], {}
    for name in ecfg.models:
        t = time.time()
        std = np.zeros(len(true))
        probs = None
        if name == "category_mean":
            m = CategoryMean().fit(tr.flat, ytr, wtr); p = m.predict(te.flat)
        elif name == "ols_sales":
            m = OLSSales(ecfg.episode).fit(tr.flat, ytr, wtr); p = m.predict(te.flat)
        elif name == "xgboost":
            m = XGBoostModel(seed=ecfg.train.seed).fit(tr.flat, ytr, wtr, val=(va.flat, yva)); p = m.predict(te.flat)
        else:
            if name == "transformer_pt":
                if pretrained is None:
                    continue
                m = SeqTrainer.load(pretrained)
                m.kind = "transformer_pt"
                m.fit(tr, ytr, wtr, va, yva, wva, lr=3e-4, epochs=max(6, ecfg.train.epochs // 2), log=log)
            else:
                m = SeqTrainer(name, d["n_cat"], ecfg.train).fit(tr, ytr, wtr, va, yva, wva, log=log)
            p, std, probs = m.predict(te, mc=ecfg.train.mc_samples if name.startswith("transformer") else 0)
            if save_models:
                m.save(out / "models" / f"s{s}" / name)
        timing[name] = time.time() - t
        preds[f"pred_{name}"] = p
        preds[f"std_{name}"] = std
        if probs is not None:
            preds[f"cls_{name}"] = probs.argmax(1)
        r = {"sparsity": s, "model": name, "subset": "all", **metrics(p, true, label, std, probs), "train_sec": timing[name]}
        rows.append(r)
        cold = preds["hist_purchases"].to_numpy() < 5
        if cold.sum() > 30:
            rows.append({"sparsity": s, "model": name, "subset": "cold(<5 past sales)",
                         **metrics(p[cold], true[cold], label[cold], std[cold],
                                   None if probs is None else probs[cold]), "n": int(cold.sum())})
        log(f"[s={s}] {name:15s} MAE={r['mae']:.3f} F1={r['macro_f1']:.3f} rho={r['spearman']:.3f} ({timing[name]:.0f}s)")

    # pricing backtest: latest episode per test product (most history), true demand curve
    last = preds.sort_values("t0_day").groupby("product_id").tail(1)
    prod = last.merge(d["products"][["product_id", "base_price", "unit_cost"]], on="product_id")
    price_rows = []
    for name in ecfg.models:
        if f"pred_{name}" not in prod:
            continue
        for obj in ("revenue", "profit"):
            price_rows.append({"sparsity": s, "model": name, "objective": obj,
                               **backtest(prod, prod[f"pred_{name}"], prod[f"std_{name}"], ecfg.pricing, obj)})
    log(f"[s={s}] done in {time.time() - t0:.0f}s")
    return {"metrics": rows, "pricing": price_rows, "targets": _target_quality(d["episodes"], s),
            "preds": preds, "data": d}


def run_sweep(ecfg: ExperimentConfig | None = None, out: Path = ARTIFACTS, demo_sparsity: float = 0.1,
              log=print) -> pd.DataFrame:
    ecfg = ecfg or ExperimentConfig()
    res_dir = out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "config.json").write_text(json.dumps(asdict(ecfg), indent=2, default=str))
    pre = pretrain_transformer(ecfg, out, log) if "transformer_pt" in ecfg.models else None
    allm, allp, allt = [], [], []
    for s in ecfg.sparsity_levels:
        cfg = replace(ecfg, sim=replace(ecfg.sim, sparsity=s))
        demo = abs(s - demo_sparsity) < 1e-9
        r = run_level(cfg, out, pre, save_models=demo, log=log)
        allm += r["metrics"]; allp += r["pricing"]; allt += r["targets"]
        r["preds"].to_parquet(res_dir / f"preds_s{s}.parquet")
        if demo:  # data the dashboard / API need
            dd = out / "demo"
            dd.mkdir(exist_ok=True)
            r["data"]["products"].to_parquet(dd / "products.parquet")
            r["data"]["panel"].to_parquet(dd / "panel.parquet")
            r["data"]["episodes"].to_parquet(dd / "episodes.parquet")
            np.save(dd / "market_index.npy", r["data"]["mi"])
            (dd / "meta.json").write_text(json.dumps({"sparsity": s, "k": r["data"]["target_builder"].k,
                                                      "cat_mean": r["data"]["target_builder"].cat_mean}))
        pd.DataFrame(allm).to_csv(res_dir / "metrics.csv", index=False)
        pd.DataFrame(allp).to_csv(res_dir / "pricing.csv", index=False)
        pd.DataFrame(allt).to_csv(res_dir / "target_quality.csv", index=False)
    return pd.DataFrame(allm)
