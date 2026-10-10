from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / y.sum())


def bias(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float((yhat - y).sum() / y.sum())


def pinball(y, q_pred, q: float) -> float:
    d = np.asarray(y, float) - np.asarray(q_pred, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def mase(test: pd.DataFrame, history: pd.DataFrame, col: str) -> float:
    """Mean absolute scaled error, scale = in-sample MAE of a 7-day seasonal naive per series
    (last 365 days of history). Averaged over series. < 1 means better than seasonal naive."""
    h = history.dropna(subset=["y"]).sort_values("date")
    h = h[h["date"] > h["date"].max() - pd.Timedelta(days=365)]
    h["prev"] = h.groupby(["store_id", "item_id"])["y"].shift(7)
    scale = (h["y"] - h["prev"]).abs().groupby([h.store_id, h.item_id]).mean()
    err = (test["y"] - test[col]).abs().groupby([test.store_id, test.item_id]).mean()
    return float((err / scale.reindex(err.index)).replace([np.inf], np.nan).mean())
