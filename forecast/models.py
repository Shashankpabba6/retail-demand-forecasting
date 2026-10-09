from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import CAT_FEATURES, FEATURES

QUANTILES = (0.1, 0.5, 0.9)


def _prep(X: pd.DataFrame) -> pd.DataFrame:
    X = X[FEATURES].copy()
    X["category"] = X["category"].cat.codes
    return X


def _hgb(**kw) -> HistGradientBoostingRegressor:
    params = dict(learning_rate=0.06, max_iter=400, max_leaf_nodes=63, min_samples_leaf=80,
                  l2_regularization=1.0, categorical_features=[FEATURES.index(c) for c in CAT_FEATURES],
                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=0)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


class GlobalForecaster:
    """One model for all 500 series. Poisson loss for the point forecast (counts, mean-unbiased),
    quantile loss for the 10th/50th/90th percentiles."""

    def __init__(self, quantiles=QUANTILES, max_iter: int = 400):
        self.quantiles = quantiles
        self.point = _hgb(loss="poisson", max_iter=max_iter)
        self.q = {q: _hgb(loss="quantile", quantile=q, max_iter=max_iter) for q in quantiles}

    def fit(self, train: pd.DataFrame) -> "GlobalForecaster":
        t = train.dropna(subset=["y", "lag_56"])     # need some history; y is NaN on stockout days
        X, y = _prep(t), t["y"].to_numpy()
        self.point.fit(X, y)
        for m in self.q.values():
            m.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = _prep(df)
        out = pd.DataFrame({"yhat": np.clip(self.point.predict(X), 0, None)}, index=df.index)
        qs = np.column_stack([np.clip(self.q[q].predict(X), 0, None) for q in self.quantiles])
        qs.sort(axis=1)  # quantile models are fit independently; enforce no crossing
        for i, q in enumerate(self.quantiles):
            out[f"q{int(q * 100)}"] = qs[:, i]
        return out


def seasonal_naive(history: pd.DataFrame, horizon_dates: pd.DataFrame) -> pd.Series:
    """Last observed (non-stockout) value on the same weekday before the forecast origin."""
    h = history.dropna(subset=["y"]).copy()
    h["dow"] = h["date"].dt.dayofweek
    last = h.sort_values("date").groupby(["store_id", "item_id", "dow"])["y"].last()
    key = pd.MultiIndex.from_arrays([horizon_dates.store_id, horizon_dates.item_id, horizon_dates.date.dt.dayofweek])
    return pd.Series(last.reindex(key).to_numpy(), index=horizon_dates.index)


def mean_same_weekday(history: pd.DataFrame, horizon_dates: pd.DataFrame, weeks: int = 4) -> pd.Series:
    h = history.dropna(subset=["y"]).copy()
    h = h[h["date"] > h["date"].max() - pd.Timedelta(days=7 * weeks)]
    h["dow"] = h["date"].dt.dayofweek
    m = h.groupby(["store_id", "item_id", "dow"])["y"].mean()
    key = pd.MultiIndex.from_arrays([horizon_dates.store_id, horizon_dates.item_id, horizon_dates.date.dt.dayofweek])
    return pd.Series(m.reindex(key).to_numpy(), index=horizon_dates.index)
