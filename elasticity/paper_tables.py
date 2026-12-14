"""Generate LaTeX tables for the paper from artifacts/results. Every number in the paper comes from here.

Statistics: cluster (product-level) bootstrap, because episodes of one product are correlated.
    python -m elasticity.paper_tables
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import ARTIFACTS, ROOT, SimConfig

RES = ARTIFACTS / "results"
OUT = ROOT / "paper" / "tables"
NAMES = {"category_mean": "Category mean", "ols_sales": "OLS on sales", "xgboost": "XGBoost",
         "lstm": "LSTM", "gru": "GRU", "transformer": "Transformer (ours)", "transformer_pt": "Transformer + pretrain"}
ORDER = list(NAMES)
B = 2000


def _levels():
    return sorted([float(p.stem.split("_s")[1]) for p in RES.glob("preds_s*.parquet") if "seed" not in p.stem], reverse=True)


def _preds(s, seed=None):
    return pd.read_parquet(RES / (f"preds_s{s}.parquet" if seed is None else f"preds_s{s}_seed{seed}.parquet"))


def cluster_boot(df, cols, stat, rng):
    """Resample products with replacement; returns (B, len(cols)) bootstrap stats."""
    g = df.groupby("product_id")
    idx = list(g.indices.values())
    out = np.empty((B, len(cols)))
    arr = df[cols].to_numpy()
    for b in range(B):
        pick = rng.integers(0, len(idx), len(idx))
        rows = np.concatenate([idx[k] for k in pick])
        out[b] = stat(arr[rows])
    return out


def _fmt_best(vals: dict, lower=True, fmt="{:.3f}"):
    best = min(vals.values()) if lower else max(vals.values())
    return {k: (r"\textbf{" + fmt.format(v) + "}" if np.isclose(v, best) else fmt.format(v)) for k, v in vals.items()}


def table_main(rng):
    levels = _levels()
    m = pd.read_csv(RES / "metrics.csv")
    rows_mae, rows_f1 = {k: [] for k in ORDER}, {k: [] for k in ORDER}
    for s in levels:
        p = _preds(s)
        models = [k for k in ORDER if f"pred_{k}" in p]
        errs = pd.DataFrame({k: (p[f"pred_{k}"] - p.true_elasticity).abs() for k in models})
        errs["product_id"] = p.product_id
        bs = cluster_boot(errs, models, lambda a: a.mean(0), rng)
        mae = {k: errs[k].mean() for k in models}
        fm = _fmt_best(mae)
        for j, k in enumerate(models):
            lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
            rows_mae[k].append(f"{fm[k]}\\,{{\\scriptsize[{lo:.2f},{hi:.2f}]}}")
        f1 = {k: float(m[(m.sparsity == s) & (m.model == k) & (m.subset == "all")].macro_f1.iloc[0]) for k in models}
        ff = _fmt_best(f1, lower=False)
        for k in models:
            rows_f1[k].append(ff[k])
    head = " & ".join(f"{int(s * 100)}\\%" for s in levels)

    def tex(rows, cap, lab, colspec):
        body = "\n".join(f"{NAMES[k]} & " + " & ".join(v) + r" \\" for k, v in rows.items() if v)
        return (f"\\begin{{table*}}[!t]\\centering\\caption{{{cap}}}\\label{{{lab}}}\n"
                f"\\begin{{tabular}}{{l{colspec}}}\\toprule\n Model & {head} \\\\\\midrule\n{body}\n\\bottomrule\\end{{tabular}}\\end{{table*}}\n")

    (OUT / "main_mae.tex").write_text(tex(rows_mae,
        "MAE of estimated elasticity against the true elasticity on test products, by traffic level (share of full traffic). "
        "Brackets: 95\\% product-level cluster-bootstrap interval. Best per column in bold.", "tab:mae", "c" * len(levels)))
    f1tab = tex(rows_f1, "Macro-F1 of the three-way classification (inelastic / neutral / elastic) against the true class.",
                "tab:f1", "c" * len(levels)).replace("table*", "table").replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    (OUT / "main_f1.tex").write_text(f1tab)
    return levels


def table_cold(levels):
    m = pd.read_csv(RES / "metrics.csv")
    c = m[m.subset != "all"]
    rows = []
    for k in ORDER:
        vals = []
        for s in levels:
            r = c[(c.sparsity == s) & (c.model == k)]
            vals.append(r.mae.iloc[0] if len(r) else np.nan)
        rows.append((k, vals))
    best = [np.nanmin([v[j] for _, v in rows]) for j in range(len(levels))]
    body = "\n".join(f"{NAMES[k]} & " + " & ".join(("\\textbf{%.3f}" if np.isclose(x, b) else "%.3f") % x for x, b in zip(v, best)) + r" \\" for k, v in rows)
    ns = [int(c[(c.sparsity == s)].n.iloc[0]) for s in levels]
    head = " & ".join(f"{int(s * 100)}\\% ($n$={n})" for s, n in zip(levels, ns))
    (OUT / "cold.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{MAE on \\emph{cold} test episodes (fewer than five purchases in the "
        "product's entire history before the price change).}\\label{tab:cold}\n\\resizebox{\\columnwidth}{!}{"
        f"\\begin{{tabular}}{{l{'c' * len(levels)}}}\\toprule\n Model & {head} \\\\\\midrule\n{body}\n\\bottomrule\\end{{tabular}}}}\\end{{table}}\n")


def table_targets(levels):
    t = pd.read_csv(RES / "target_quality.csv")
    names = {"target_naive": "Sales only, raw", "target_purchase": "Sales, market-normalized",
             "target_funnel": "Demand score (calibrated)", "target_blend": "Blend (sales + demand score)",
             "target": "Blend + shrinkage (used)"}
    body = []
    for k, n in names.items():
        vals = [t[(t.target == k) & (t.sparsity == s)].mae.iloc[0] for s in levels]
        body.append(f"{n} & " + " & ".join(f"{v:.3f}" for v in vals) + r" \\")
    head = " & ".join(f"{int(s * 100)}\\%" for s in levels)
    (OUT / "targets.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Quality of training labels: MAE of each single-episode label definition "
        "against the true elasticity (all episodes).}\\label{tab:targets}\n\\resizebox{\\columnwidth}{!}{"
        f"\\begin{{tabular}}{{l{'c' * len(levels)}}}\\toprule\n Label & {head} \\\\\\midrule\n" + "\n".join(body) +
        "\n\\bottomrule\\end{tabular}}\\end{table}\n")


def table_pricing(levels):
    p = pd.read_csv(RES / "pricing.csv")
    p = p[p.objective == "revenue"]
    show = [levels[0], levels[-2], levels[-1]] if len(levels) >= 3 else levels
    body = []
    for k in ORDER:
        cells = []
        for s in show:
            r = p[(p.model == k) & (p.sparsity == s)]
            cells += [f"{r.uplift_pct.iloc[0]:.2f}", f"{r.oracle_capture_pct.iloc[0]:.0f}", f"{r.harmful_pct.iloc[0]:.0f}"]
        body.append(f"{NAMES[k]} & " + " & ".join(cells) + r" \\")
    orc = [p[p.sparsity == s].oracle_uplift_pct.iloc[0] for s in show]
    body.append("Oracle (true $\\varepsilon$) & " + " & ".join(f"{o:.2f} & 100 & 0" for o in orc) + r" \\")
    grp = " & ".join(f"\\multicolumn{{3}}{{c}}{{{int(s * 100)}\\% traffic}}" for s in show)
    sub = " & ".join(["Upl. & Cap. & Harm"] * len(show))
    (OUT / "pricing.tex").write_text(
        "\\begin{table*}[!t]\\centering\\caption{Pricing backtest on test products under the true demand curves "
        "(revenue objective, one $\\pm10\\%$ step). Upl.: revenue uplift (\\%) vs.\\ keeping prices; Cap.: share of the "
        "oracle's uplift captured (\\%); Harm: share of price moves that reduced revenue (\\%).}\\label{tab:pricing}\n"
        f"\\begin{{tabular}}{{l{'ccc' * len(show)}}}\\toprule\n & {grp} \\\\\n Model & {sub} \\\\\\midrule\n" + "\n".join(body) +
        "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def table_pricing_compact(levels):
    p = pd.read_csv(RES / "pricing.csv")
    p = p[p.objective == "revenue"]
    show = [levels[0], levels[-2], levels[-1]]
    rows = []
    for k in ORDER:
        cells = []
        for s in show:
            r = p[(p.model == k) & (p.sparsity == s)]
            cells += [f"{r.oracle_capture_pct.iloc[0]:.0f}", f"{r.harmful_pct.iloc[0]:.0f}"]
        rows.append(f"{NAMES[k].replace(' (ours)', '').replace('Transformer + pretrain', 'Transf. + pretrain')} & " + " & ".join(cells) + r" \\")
    grp = " & ".join(f"\\multicolumn{{2}}{{c}}{{{int(s * 100)}\\%}}" for s in show)
    (OUT / "pricing_compact.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Pricing backtest under the true demand curves (revenue, one $\\pm10\\%$ step): "
        "Cap.\\ = share of the oracle's uplift captured (\\%), Harm = share of price moves that lost revenue (\\%), by traffic level.}"
        "\\label{tab:pricing}\n\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lcccccc}\\toprule\n"
        f" & {grp} \\\\\n Model & " + " & ".join(["Cap. & Harm"] * len(show)) + " \\\\\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}}\\end{table}\n")


def table_seeds(rng):
    f = RES / "seeds.csv"
    if not f.exists():
        return None
    sd = pd.read_csv(f)
    base = pd.read_csv(RES / "metrics.csv")
    base = base[base.model.isin(sd.model.unique())].assign(seed=7)
    allm = pd.concat([sd, base[base.sparsity.isin(sd.sparsity.unique())]])
    allm = allm[allm.subset == "all"]
    levels = sorted(allm.sparsity.unique(), reverse=True)
    rows, stats = [], {}
    for k in [m for m in ORDER if m in allm.model.unique()]:
        cells = []
        for s in levels:
            g = allm[(allm.model == k) & (allm.sparsity == s)]
            cells.append(f"{g.mae.mean():.3f} $\\pm$ {g.mae.std(ddof=1):.3f} & {g.macro_f1.mean():.3f} $\\pm$ {g.macro_f1.std(ddof=1):.3f}")
            stats[(k, s)] = (g.mae.mean(), g.mae.std(ddof=1), len(g))
        rows.append(f"{NAMES[k]} & " + " & ".join(cells) + r" \\")
    # paired seed-averaged comparison: transformer vs others, product cluster bootstrap on seed-averaged errors
    tests = []
    for s in levels:
        seeds = sorted(allm[allm.sparsity == s].seed.unique())
        frames = [_preds(s) if sv == 7 else _preds(s, sv) for sv in seeds]
        p0 = frames[0]
        xgb_err = (p0["pred_xgboost"] - p0.true_elasticity).abs() if "pred_xgboost" in p0 else None
        avg = {}
        for k in ("transformer", "gru", "lstm"):
            avg[k] = np.mean([(f[f"pred_{k}"] - f.true_elasticity).abs().to_numpy() for f in frames], axis=0)
        if xgb_err is not None:
            avg["xgboost"] = xgb_err.to_numpy()
        for other in ("gru", "lstm", "xgboost"):
            if other not in avg:
                continue
            d = pd.DataFrame({"d": avg["transformer"] - avg[other], "product_id": p0.product_id})
            bs = cluster_boot(d, ["d"], lambda a: a.mean(0), rng)[:, 0]
            pval = 2 * min((bs >= 0).mean(), (bs <= 0).mean())
            tests.append({"sparsity": s, "vs": other, "delta": d.d.mean(), "lo": np.percentile(bs, 2.5),
                          "hi": np.percentile(bs, 97.5), "p": max(pval, 1 / B)})
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{int(s * 100)}\\% traffic}}" for s in levels)
    nseed = allm.groupby(["model", "sparsity"]).seed.nunique().min()
    (OUT / "seeds.tex").write_text(
        f"\\begin{{table}}[!t]\\centering\\caption{{Robustness over {nseed} training seeds (same data): mean $\\pm$ s.d.}}"
        "\\label{tab:seeds}\n\\resizebox{\\columnwidth}{!}{"
        f"\\begin{{tabular}}{{l{'cc' * len(levels)}}}\\toprule\n & {head} \\\\\n Model & " +
        " & ".join(["MAE & Macro-F1"] * len(levels)) + " \\\\\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    tt = pd.DataFrame(tests)
    body = "\n".join(f"{int(r.sparsity * 100)}\\% & Transformer $-$ {NAMES[r.vs]} & {r.delta:+.3f} & [{r.lo:+.3f}, {r.hi:+.3f}] & {r.p:.3f} \\\\"
                     for r in tt.itertuples())
    (OUT / "tests.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Paired difference in MAE (Transformer minus baseline; negative favors the "
        "Transformer), seed-averaged neural predictions, 95\\% product-level cluster-bootstrap interval and two-sided "
        "bootstrap $p$-value.}\\label{tab:tests}\n\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llccc}\\toprule\n"
        "Traffic & Comparison & $\\Delta$MAE & 95\\% CI & $p$ \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    return {"stats": {f"{k}@{s}": v for (k, s), v in stats.items()}, "tests": tt.to_dict(orient="records")}


def table_sim():
    c = SimConfig()
    rows = [("Products / categories / days", f"{c.n_products} / {c.n_categories} / {c.n_days}"),
            ("Median daily views (full traffic), log-sd", f"{c.views_median:g}, {c.views_sigma:g}"),
            ("View$\\to$cart / cart$\\to$checkout", f"{c.view_to_cart:g} / {c.cart_to_checkout:g}"),
            ("Checkout$\\to$attempt / payment success", f"{c.checkout_to_attempt:g} / {c.attempt_success:g}"),
            ("Elasticity share by stage (view, cart, chk., pay)", ", ".join(f"{w:g}" for w in c.stage_weights) + f" (Dirichlet, conc. {c.stage_weight_concentration:g})"),
            ("Category elasticity range; product s.d.", f"[{c.category_elasticity_range[0]:g}, {c.category_elasticity_range[1]:g}]; {c.product_elasticity_sd:g}"),
            ("Days between price changes; change size", f"U[{c.price_change_every[0]}, {c.price_change_every[1]}); $\\pm$U[{c.price_change_size[0]:g}, {c.price_change_size[1]:g}]"),
            ("Festival windows; demand lift; discount prob.", f"days 40--45, 100--105; $\\times${c.festival_lift:g}; {c.festival_discount_prob:g}"),
            ("Daily demand shock", f"Gamma, s.d. {1 / np.sqrt(c.daily_shock_shape):.2f}"),
            ("Products launched mid-period", f"{int(100 * c.launch_fraction)}\\%"),
            ("Traffic levels (sparsity)", "100\\%, 50\\%, 25\\%, 10\\%, 5\\%")]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    (OUT / "sim.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Simulator configuration.}\\label{tab:sim}\n\\resizebox{\\columnwidth}{!}{"
        "\\begin{tabular}{ll}\\toprule Parameter & Value \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}}\\end{table}\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    levels = table_main(rng)
    table_cold(levels)
    table_targets(levels)
    table_pricing(levels)
    table_pricing_compact(levels)
    table_sim()
    st = table_seeds(rng)
    if st:
        (RES / "seed_tests.json").write_text(json.dumps(st, indent=2, default=float))
    print("tables ->", OUT)


if __name__ == "__main__":
    main()
