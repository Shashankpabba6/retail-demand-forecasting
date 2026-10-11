"""Fit on all history and forecast the next 28 days for every store x item.

    python -m forecast.predict --out reports/forecast_next_28d.csv
Future prices / promos come from the (planned) promo calendar; here we assume list price.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import data
from .features import HORIZON, add_features
from .models import GlobalForecaster

ROOT = Path(__file__).resolve().parent.parent


def future_frame(raw: pd.DataFrame, promo_calendar: pd.DataFrame | None = None) -> pd.DataFrame:
    last = raw["date"].max()
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    series = raw.drop_duplicates(["store_id", "item_id"])[["store_id", "item_id", "category", "list_price"]]
    fut = series.merge(pd.DataFrame({"date": dates}), how="cross")
    fut["promo_pct"] = 0.0
    if promo_calendar is not None:
        fut = fut.drop(columns="promo_pct").merge(promo_calendar, on=["date", "store_id", "item_id"], how="left")
        fut["promo_pct"] = fut["promo_pct"].fillna(0.0)
    fut["price"] = fut["list_price"] * (1 - fut["promo_pct"])
    fut["sales"] = pd.NA
    fut["stockout"] = False
    fest = data.festival_index(pd.DatetimeIndex(dates))
    for c in fest:
        fut[f"fest_{c}"] = fut["date"].map(fest[c]).astype(float)
    return fut


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "forecast_next_28d.csv"))
    a = ap.parse_args(argv)
    raw = data.load(ROOT / "data" / "sales.parquet")
    fut = future_frame(raw)
    both = pd.concat([raw, fut], ignore_index=True)
    both["sales"] = pd.to_numeric(both["sales"])
    feat = add_features(both)
    hist = feat[feat["date"] <= raw["date"].max()]
    model = GlobalForecaster().fit(hist)
    f = feat[feat["date"] > raw["date"].max()]
    out = f[["date", "store_id", "item_id", "category"]].join(model.predict(f)).round(2)
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out):,} rows ({out.date.min().date()} .. {out.date.max().date()}) -> {a.out}")


if __name__ == "__main__":
    main()
