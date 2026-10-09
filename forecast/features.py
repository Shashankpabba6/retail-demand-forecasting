"""Features for a single global model that forecasts 1-28 days ahead.

Every lag is >= HORIZON (28), so at forecast time every feature is already known for every day
of the horizon. That's what makes one model valid for all horizons without leakage. Covariates
that are *planned* in advance (price, promo calendar, festivals, calendar) are used as-is.

Stockout days are censored: sales < demand. They're masked to NaN before computing lag
features (so an empty shelf doesn't look like a drop in demand) and excluded from the training
target and from scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 28
KEYS = ["store_id", "item_id"]
CAT_FEATURES = ["store_id", "item_id", "category"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    clean = df["sales"].where(~df["stockout"])
    g = clean.groupby([df.store_id, df.item_id], sort=False)

    out = df.copy()
    out["y"] = clean
    for lag in (28, 35, 42, 49, 56, 364):
        out[f"lag_{lag}"] = g.shift(lag)
    out["same_dow_mean_4"] = out[["lag_28", "lag_35", "lag_42", "lag_49"]].mean(axis=1)
    shifted = g.shift(HORIZON)
    gs = shifted.groupby([df.store_id, df.item_id], sort=False)
    out["roll_mean_7"] = gs.transform(lambda s: s.rolling(7, min_periods=3).mean())
    out["roll_mean_28"] = gs.transform(lambda s: s.rolling(28, min_periods=10).mean())
    out["roll_std_28"] = gs.transform(lambda s: s.rolling(28, min_periods=10).std())
    out["roll_mean_91"] = gs.transform(lambda s: s.rolling(91, min_periods=30).mean())
    out["trend_ratio"] = out["roll_mean_28"] / out["roll_mean_91"]
    # share of recent days that were stockouts (high = our history understates demand)
    so = df["stockout"].astype(float).groupby([df.store_id, df.item_id], sort=False).shift(HORIZON)
    out["stockout_rate_28"] = so.groupby([df.store_id, df.item_id], sort=False).transform(
        lambda s: s.rolling(28, min_periods=1).mean())

    d = out["date"]
    out["dow"] = d.dt.dayofweek
    out["month"] = d.dt.month
    out["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    out["price_ratio"] = out["price"] / out["list_price"]
    out["log_price"] = np.log(out["price"])
    out["category"] = out["category"].astype("category")
    return out


FEATURES = [
    "store_id", "item_id", "category", "dow", "month", "doy_sin", "doy_cos",
    "price_ratio", "log_price", "promo_pct", "fest_diwali", "fest_holi", "fest_new_year", "fest_eid",
    "lag_28", "lag_35", "lag_42", "lag_49", "lag_56", "lag_364", "same_dow_mean_4",
    "roll_mean_7", "roll_mean_28", "roll_std_28", "roll_mean_91", "trend_ratio", "stockout_rate_28",
]
