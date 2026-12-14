"""REST API for elasticity scores and price recommendations.

    uvicorn api.main:app --port 8000      ->  docs at http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elasticity.inference import Predictor  # noqa: E402

app = FastAPI(title="Behavioural Price Elasticity API",
              description="Transformer-based elasticity estimation from customer behavioural signals.",
              version="1.0.0")


@lru_cache(maxsize=1)
def predictor() -> Predictor:
    return Predictor()


class DayRecord(BaseModel):
    day: int = Field(..., description="Day number (any origin; consecutive days = consecutive integers)")
    price: float = Field(..., gt=0)
    views: int = 0
    carts: int = 0
    removes: int = 0
    checkouts: int = 0
    attempts: int = 0
    purchases: int = 0
    festival: int = 0


class PredictRequest(BaseModel):
    category: int = Field(..., ge=0, le=7)
    unit_cost: float | None = Field(None, gt=0)
    has_checkout_signals: bool = True
    history: list[DayRecord] = Field(..., min_length=3)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/products")
def products(limit: int = 50):
    p = predictor().products
    if p is None:
        raise HTTPException(404, "no demo catalogue loaded")
    cols = ["product_id", "category", "base_price", "unit_cost", "popularity"]
    return p[cols].head(limit).round(2).to_dict(orient="records")


@app.get("/products/{product_id}/elasticity")
def product_elasticity(product_id: int):
    pr = predictor()
    if pr.dense is None or product_id not in pr.dense:
        raise HTTPException(404, "unknown product")
    return pr.predict_product(product_id)


@app.post("/predict")
def predict(req: PredictRequest):
    return predictor().predict_history([r.model_dump() for r in req.history], req.category,
                                       req.unit_cost, req.has_checkout_signals)
