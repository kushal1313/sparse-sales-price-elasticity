"""Streamlit dashboard:  streamlit run app/dashboard.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from elasticity.config import ARTIFACTS, ELASTIC_MIN, INELASTIC_MAX  # noqa: E402
from elasticity.inference import Predictor  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#8a8a8a"
st.set_page_config(page_title="Dynamic Price Elasticity - Transformer", layout="wide")


@st.cache_resource
def load():
    return Predictor()


def _layout(fig, title, ytitle, h=280):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14)), height=h, margin=dict(l=10, r=10, t=40, b=10),
                      yaxis_title=ytitle, xaxis_title="Day", hovermode="x unified", plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    fig.update_xaxes(gridcolor="#eeeeee"); fig.update_yaxes(gridcolor="#eeeeee")
    return fig


st.title("Transformer-Based Dynamic Price Elasticity Modeling")
st.caption("Estimates how price-sensitive each product is from views, carts, checkouts and payment attempts — "
           "built for products with too few sales for classic demand models.")

if not (ARTIFACTS / "demo" / "meta.json").exists():
    st.error("No trained artifacts found. Run `make sweep` (or `make quick`) first.")
    st.stop()

pred = load()
tab1, tab2, tab3 = st.tabs(["Product explorer", "Model comparison", "How it works"])

with tab1:
    prods = pred.products.copy()
    sales = pred.panel.groupby("product_id").purchases.sum()
    prods["total_sales"] = prods.product_id.map(sales).fillna(0).astype(int)
    c1, c2 = st.columns([1, 3])
    with c1:
        cat = st.selectbox("Category", ["All"] + sorted(prods.category.unique().tolist()))
        sparse_only = st.checkbox("Only sparse products (< 10 sales)", value=False)
        view = prods if cat == "All" else prods[prods.category == cat]
        if sparse_only:
            view = view[view.total_sales < 10]
        view = view.sort_values("total_sales")
        pid = st.selectbox("Product", view.product_id.tolist(),
                           format_func=lambda i: f"#{i}  (sales: {int(prods.set_index('product_id').total_sales[i])})")
    r = pred.predict_product(int(pid))
    with c2:
        k = st.columns(4)
        k[0].metric("Predicted elasticity", f"{r['elasticity']:.2f}", help="|% change in demand| per 1% price change")
        k[1].metric("90% interval", f"{r['interval90'][0]:.2f} – {r['interval90'][1]:.2f}")
        k[2].metric("Class", r["class"].title())
        k[3].metric("Recommendation", f"{r['action'].title()} → ₹{r['recommended_price']:,.0f}",
                    delta=f"{100 * (r['recommended_price'] / r['current_price'] - 1):+.0f}% from ₹{r['current_price']:,.0f}",
                    delta_color="off")
        if "true_elasticity_simulated" in r:
            st.info(f"Simulator ground truth for this product: **{r['true_elasticity_simulated']:.2f}** "
                    f"(available only because the data is simulated — used to measure model error).")

    h = pred.panel[pred.panel.product_id == pid]
    a, b = st.columns(2)
    with a:
        f = go.Figure(go.Scatter(x=h.day, y=h.price, mode="lines", line=dict(shape="hv", color=BLUE, width=2), name="Price"))
        st.plotly_chart(_layout(f, "Price history", "Price (₹)"), width="stretch")
    with b:
        f = go.Figure()
        for col, c in [("views", BLUE), ("carts", ORANGE), ("checkouts", AQUA), ("purchases", VIOLET)]:
            f.add_trace(go.Scatter(x=h.day, y=h[col], mode="lines", line=dict(color=c, width=2), name=col.title()))
        st.plotly_chart(_layout(f, "Customer behavior funnel (daily)", "Events"), width="stretch")

    a, b = st.columns(2)
    with a:
        days = -np.array(r["attention_days_before"])
        f = go.Figure(go.Bar(x=days, y=r["attention"], marker_color=BLUE, name="Attention",
                             hovertemplate="%{x} days: %{y:.3f}<extra></extra>"))
        f = _layout(f, "What the model looked at (last-layer attention)", "Attention weight")
        f.update_xaxes(title="Days before today")
        st.plotly_chart(f, width="stretch")
    with b:
        chg = st.slider("What-if: change price by (%)", -30, 30, 0, 1)
        x = np.linspace(-30, 30, 61)
        e, lo, hi = r["elasticity"], *r["interval90"]
        rev = lambda eps: 100 * ((1 + x / 100) ** (1 - eps) - 1)
        f = go.Figure()
        f.add_trace(go.Scatter(x=x, y=rev(hi), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=x, y=rev(lo), fill="tonexty", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0),
                               name="90% interval"))
        f.add_trace(go.Scatter(x=x, y=rev(e), line=dict(color=BLUE, width=2), name="Expected"))
        f.add_vline(x=chg, line=dict(color=GREY, dash="dot"))
        f = _layout(f, "Projected revenue change", "Revenue change (%)")
        f.update_xaxes(title="Price change (%)")
        st.plotly_chart(f, width="stretch")
        y = 100 * ((1 + chg / 100) ** (1 - e) - 1)
        r1, r2 = sorted([100 * ((1 + chg / 100) ** (1 - hi) - 1), 100 * ((1 + chg / 100) ** (1 - lo) - 1)])
        st.write(f"At **{chg:+d}%** price, expected revenue change **{y:+.1f}%** (range {r1:+.1f}% to {r2:+.1f}%).")

with tab2:
    res = ARTIFACTS / "results"
    if (res / "RESULTS.md").exists():
        figs = sorted((ARTIFACTS / "figures").glob("*.png"))
        for i in range(0, len(figs), 2):
            cols = st.columns(2)
            for c, fp in zip(cols, figs[i:i + 2]):
                c.image(str(fp), width="stretch")
        st.markdown((res / "RESULTS.md").read_text())
    else:
        st.warning("Run `make report` to generate comparison figures.")

with tab3:
    st.markdown(f"""
**Pipeline**
1. **Data** – REES46 clickstream (views, carts, purchases) + a calibrated simulator that adds checkout and payment
   signals and gives every product a known true elasticity (the answer key).
2. **Episodes** – every price change is an experiment: behavior *before* the change is the model input,
   the response *after* it builds the label (no leakage; products split train/val/test).
3. **Labels** – sales response blended with a funnel demand score, normalised by market traffic (festivals),
   and shrunk toward the category average when data is thin.
4. **Model** – Transformer encoder over irregular event-day sequences (Time2Vec time encoding, padding masks),
   two heads: elasticity score + class. Monte-Carlo dropout gives the uncertainty interval.
5. **Pricing** – elastic (> {ELASTIC_MIN}) → cut 10%; inelastic (< {INELASTIC_MAX}) → raise 10%; neutral or
   uncertain direction → hold. Never below cost + 10% margin.
""")
