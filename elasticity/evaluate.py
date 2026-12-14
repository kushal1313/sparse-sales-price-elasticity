"""Metrics: estimation error vs TRUE elasticity, classification, interval calibration."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score

from .config import elasticity_class


def metrics(pred, true, label=None, std=None, probs=None) -> dict:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    err = pred - true
    out = {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "spearman": float(spearmanr(pred, true).correlation),
        "r2": float(1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum()),
    }
    yc = elasticity_class(true)
    pc = probs.argmax(1) if probs is not None else elasticity_class(pred)
    out["macro_f1"] = float(f1_score(yc, pc, average="macro", labels=[0, 1, 2]))
    out["accuracy"] = float((yc == pc).mean())
    if label is not None:
        out["mae_vs_label"] = float(np.abs(pred - np.asarray(label)).mean())
    if std is not None and np.any(np.asarray(std) > 0):
        out["coverage90"] = float((np.abs(err) <= 1.645 * np.asarray(std)).mean())
    return out


def confusion(pred_cls, true) -> np.ndarray:
    return confusion_matrix(elasticity_class(true), pred_cls, labels=[0, 1, 2])
