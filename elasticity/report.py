"""Turn artifacts/results/*.csv into report-ready figures (PNG) and markdown tables."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import ARTIFACTS  # noqa: E402

# fixed categorical order (validated palette, light mode) - colour follows the model, never its rank
COLORS = {"transformer": "#257de0", "transformer_pt": "#6a4ce2", "gru": "#00b894", "lstm": "#f2a600",
          "xgboost": "#f47230", "ols_sales": "#ec4647", "category_mean": "#8a8a8a"}
LABELS = {"transformer": "Transformer (proposed)", "transformer_pt": "Transformer + dense pretraining",
          "gru": "GRU", "lstm": "LSTM", "xgboost": "XGBoost", "ols_sales": "OLS on sales (conventional)",
          "category_mean": "Category mean"}
TARGET_LABELS = {"target_naive": "Sales only (naive)", "target_purchase": "Sales, market-normalised",
                 "target_funnel": "Funnel demand score", "target_blend": "Blend (sales + funnel)",
                 "target": "Blend + category shrinkage (final)"}
TEXT, GRID = "#191919", "#e6e6e6"


def _style(ax, title, ylabel, xlabel="Traffic level (share of full data, log scale)"):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color="#666666"); ax.set_xlabel(xlabel, color="#666666")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors="#666666")


def _sparsity_axis(ax, levels):
    ax.set_xscale("log")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{int(l * 100)}%" for l in levels])
    ax.invert_xaxis()  # left = dense, right = sparse


def _lines(df, metric, title, ylabel, path, subset="all"):
    d = df[df.subset == subset]
    levels = sorted(d.sparsity.unique())
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    for m in COLORS:
        g = d[d.model == m].sort_values("sparsity")
        if g.empty:
            continue
        lw = 2.6 if m.startswith("transformer") else 1.6
        ax.plot(g.sparsity, g[metric], color=COLORS[m], lw=lw, marker="o", ms=5, label=LABELS[m],
                markeredgecolor="white", markeredgewidth=1)
    _sparsity_axis(ax, levels)
    _style(ax, title, ylabel)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def make_report(out=ARTIFACTS):
    res = out / "results"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(res / "metrics.csv")
    p = pd.read_csv(res / "pricing.csv")
    t = pd.read_csv(res / "target_quality.csv")

    _lines(m, "mae", "Elasticity error vs ground truth as data gets sparser (lower is better)",
           "MAE vs true elasticity", figs / "fig1_sparsity_mae.png")
    _lines(m, "macro_f1", "Elastic / neutral / inelastic classification (higher is better)",
           "Macro-F1 vs true class", figs / "fig2_sparsity_f1.png")
    if (m.subset != "all").any():
        _lines(m, "mae", "Cold products (fewer than 5 past sales): elasticity error",
               "MAE vs true elasticity", figs / "fig3_cold_products_mae.png", subset=m[m.subset != "all"].subset.iloc[0])

    # target quality (Issue 4 validation)
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    tcol = ["#ec4647", "#f47230", "#00b894", "#f2a600", "#257de0"]
    for c, col in zip(TARGET_LABELS, tcol):
        g = t[t.target == c].sort_values("sparsity")
        ax.plot(g.sparsity, g.mae, color=col, lw=2.6 if c == "target" else 1.6, marker="o", ms=5,
                label=TARGET_LABELS[c], markeredgecolor="white")
    _sparsity_axis(ax, sorted(t.sparsity.unique()))
    _style(ax, "Training-label quality: error of each target definition vs true elasticity", "MAE vs true elasticity")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "fig4_target_quality.png"); plt.close(fig)

    # pricing: share of the oracle's revenue uplift captured, per sparsity
    pr = p[p.objective == "revenue"]
    _lines(pr.assign(subset="all"), "oracle_capture_pct",
           "Pricing backtest: % of perfect-knowledge revenue uplift captured (higher is better)",
           "% of oracle uplift", figs / "fig5_pricing_capture.png")
    _lines(pr.assign(subset="all"), "harmful_pct",
           "Pricing backtest: share of price moves that LOST revenue (lower is better)",
           "% harmful moves", figs / "fig6_harmful_moves.png")

    # markdown tables
    lines = ["# Results\n", "All numbers are on held-out TEST products, compared to the simulator's true elasticity.\n"]
    piv = m[m.subset == "all"].pivot(index="model", columns="sparsity", values="mae").round(3)
    lines += ["## MAE vs true elasticity (rows = model, columns = traffic level)\n", piv.to_markdown(), "\n"]
    piv = m[m.subset == "all"].pivot(index="model", columns="sparsity", values="macro_f1").round(3)
    lines += ["## Macro-F1 (3 classes)\n", piv.to_markdown(), "\n"]
    if (m.subset != "all").any():
        piv = m[m.subset != "all"].pivot(index="model", columns="sparsity", values="mae").round(3)
        lines += ["## Cold products (<5 past sales): MAE\n", piv.to_markdown(), "\n"]
    piv = pr.pivot(index="model", columns="sparsity", values="oracle_capture_pct").round(1)
    lines += ["## Revenue backtest: % of oracle uplift captured\n", piv.to_markdown(), "\n"]
    piv = pr.pivot(index="model", columns="sparsity", values="harmful_pct").round(1)
    lines += ["## Revenue backtest: % of price moves that lost revenue\n", piv.to_markdown(), "\n"]
    piv = t.pivot(index="target", columns="sparsity", values="mae").round(3)
    lines += ["## Target definitions: MAE vs truth\n", piv.to_markdown(), "\n"]
    cov = m[(m.subset == "all") & m.model.str.startswith("transformer")][["model", "sparsity", "coverage90"]]
    lines += ["## Uncertainty calibration (share of truths inside the 90% interval)\n", cov.round(3).to_markdown(index=False), "\n"]
    (res / "RESULTS.md").write_text("\n".join(lines))
    print("figures ->", figs, "\ntables  ->", res / "RESULTS.md")


def paper_figures(out=ARTIFACTS, dest=None):
    """Column-width figures for the paper: no embedded title (the caption carries it), larger text."""
    from .config import ROOT
    dest = dest or ROOT / "paper" / "figures"
    m = pd.read_csv(out / "results" / "metrics.csv")
    d = m[m.subset == "all"]
    levels = sorted(d.sparsity.unique())
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(3.5, 3.3), dpi=400)
    for k in COLORS:
        g = d[d.model == k].sort_values("sparsity")
        ax.plot(g.sparsity, g.mae, color=COLORS[k], lw=2.0 if k == "transformer" else 1.2, marker="o", ms=3,
                label=LABELS[k].replace(" (conventional)", "").replace(" (proposed)", " (ours)"))
    _sparsity_axis(ax, levels)
    _style(ax, "", "MAE vs true elasticity", "Traffic level (log scale)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2)
    fig.savefig(dest / "fig1_sparsity_mae.png", bbox_inches="tight"); plt.close(fig)
