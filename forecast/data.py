"""Daily unit sales for 10 stores x 50 items (500 series), Jan 2024 - Jun 2026.

Demand = base level x trend x weekly x yearly seasonality x festival effects x promo lift x
price elasticity x noise (negative binomial). Then reality intervenes: shelves run empty,
so *sales* = min(demand, stock on hand). Those days are flagged `stockout` - their sales
understate demand, which matters both for training and for scoring forecasts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START, END = "2024-01-01", "2026-06-30"
CATEGORIES = {"staples": 12, "snacks": 10, "beverages": 10, "personal_care": 10, "household": 8}

# festival windows (approximate dates) -> multiplier on the peak day, ramping up over the week before
FESTIVALS = {
    "diwali": ["2024-11-01", "2025-10-21"],
    "holi": ["2024-03-25", "2025-03-14", "2026-03-04"],
    "new_year": ["2024-12-31", "2025-12-31"],
    "eid": ["2024-04-11", "2025-03-31", "2026-03-21"],
}
FESTIVAL_LIFT = {"staples": 1.5, "snacks": 2.2, "beverages": 1.9, "personal_care": 1.4, "household": 1.6}


def festival_index(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-day festival intensity in [0, 1] (1 on the day, ramping from 7 days before)."""
    out = pd.DataFrame(index=dates)
    for name, days in FESTIVALS.items():
        s = np.zeros(len(dates))
        for d in pd.to_datetime(days):
            delta = (d - dates).days
            s = np.maximum(s, np.where((delta >= 0) & (delta <= 7), 1 - delta / 8, 0))
        out[name] = s
    return out


def simulate(seed: int = 11, n_stores: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    T = len(dates)
    fest = festival_index(dates)
    any_fest = fest.max(axis=1).to_numpy()
    t = np.arange(T)
    dow = dates.day_of_week.to_numpy()
    doy = dates.day_of_year.to_numpy()

    items = []
    for cat, n in CATEGORIES.items():
        for _ in range(n):
            items.append((len(items) + 1, cat))

    frames = []
    for store in range(1, n_stores + 1):
        store_size = rng.lognormal(0, 0.35)
        weekend_boost = rng.uniform(1.1, 1.45)
        for item_id, cat in items:
            base = rng.lognormal(np.log(14), 0.8) * store_size
            trend = 1 + rng.normal(0.0002, 0.0003) * t
            weekly = np.where(dow >= 5, weekend_boost, 1.0) * (1 + 0.04 * np.sin(2 * np.pi * dow / 7))
            yearly_amp = {"beverages": 0.35, "snacks": 0.1}.get(cat, 0.06)
            yearly = 1 + yearly_amp * np.sin(2 * np.pi * (doy - 80) / 365.25)   # summer peak for drinks
            festival = 1 + (FESTIVAL_LIFT[cat] - 1) * any_fest

            list_price = round(float(rng.lognormal(np.log(80), 0.6)), 0)
            # promotions: ~2 a quarter, 4-10 days long, 10-30% off
            promo = np.zeros(T)
            for s in rng.choice(T - 10, size=int(T / 45), replace=False):
                promo[s:s + rng.integers(4, 11)] = rng.choice([0.1, 0.2, 0.3])
            price = list_price * (1 - promo)
            elasticity = rng.uniform(-2.2, -0.8)
            price_effect = (price / list_price) ** elasticity

            mu = base * trend * weekly * yearly * festival * price_effect
            k = 6.0  # negative-binomial dispersion
            demand = rng.negative_binomial(k, k / (k + mu))

            # inventory: periodic replenishment that sometimes undershoots -> stockouts
            # (whole units - a fractional "0.4 packets left" would hide every stockout)
            on_hand = int(round(mu[:7].sum() * 1.5))
            sales = np.empty(T, dtype=int)
            for i in range(T):
                if i % 7 == 0:
                    target = int(round(mu[i:i + 7].sum() * rng.uniform(0.85, 1.6)))   # buyer's guess
                    on_hand = max(on_hand, target)
                sold = min(int(demand[i]), on_hand)
                sales[i] = sold
                on_hand -= sold
            stockout = sales < demand   # shelf ran out before demand did

            frames.append(pd.DataFrame({
                "date": dates, "store_id": store, "item_id": item_id, "category": cat,
                "price": price.round(2), "list_price": list_price, "promo_pct": promo,
                "sales": sales, "stockout": stockout,
            }))
    df = pd.concat(frames, ignore_index=True)
    for name in FESTIVALS:
        df[f"fest_{name}"] = np.tile(fest[name].to_numpy(), n_stores * len(items)).round(3)
    return df


def load(path: Path = Path("data/sales.parquet"), **kw) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    df = simulate(**kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


if __name__ == "__main__":
    d = load()
    print(f"{len(d):,} rows, {d.groupby(['store_id', 'item_id']).ngroups} series, "
          f"stockout days {d.stockout.mean():.1%}, mean daily units {d.sales.mean():.1f}")
