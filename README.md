# Retail Demand Forecasting

28-day daily demand forecasts for **500 store × item series** (10 stores, 50 grocery/FMCG items, 2.5 years),
with a **single global gradient-boosted model**, rolling-origin backtests, calibrated prediction intervals,
and an inventory simulation that turns forecasts into ordering decisions.

## Results (4-fold rolling-origin backtest, 28-day horizon)

| model | WAPE | MASE | bias |
|---|---:|---:|---:|
| seasonal naive (last same weekday) | 52.3% | 1.07 | −2.0% |
| 4-week same-weekday mean | 42.4% | 0.87 | −1.4% |
| **global GBM (Poisson loss)** | **35.7%** | **0.74** | **−0.9%** |

- **80% intervals cover 78.4%** of actuals (quantile GBMs at q10/q50/q90, with crossing prevented)
- Aggregated to **store × category × week**, the level most replenishment planning uses, WAPE is **6.6%**
- **Inventory:** a newsvendor ordering policy built on the forecast costs **32% less** than the current rule of
  thumb (₹3.12L vs ₹4.59L lost margin + holding over 28 days) while lifting the fill rate from 96.7% to 99.0%

![example](reports/figures/example_forecast.png)

## The data

`forecast/data.py` simulates demand with trend, weekly and yearly seasonality (summer peak for beverages),
festival ramps (Diwali, Holi, Eid, New Year), promotions with item-specific price elasticity, and
negative-binomial noise. Then shelves run empty: **sales = min(demand, stock)**, and 4.4% of days are stockouts.

Stockouts are the detail most forecasting tutorials skip. On those days sales understate demand, so they are:
- **masked** before computing lag features (an empty shelf isn't a drop in demand)
- **excluded** from the training target and from scoring
- summarised as a `stockout_rate_28` feature (recent censoring means history reads low)

## Modelling choices

- **One global model**, not 500 local ones. Series share patterns (festival response, promo lift by category),
  and a global model learns them from everyone. Store, item and category are native categorical features.
- **All lags ≥ 28 days** (28/35/42/49/56/364, same-weekday means, rolling 7/28/91-day stats from day t−28).
  Every feature is known for every day of the horizon, so one model is valid for all horizons with no
  recursive error compounding and no leakage. A test changes the last 28 days of sales and checks that no
  feature on those days moves.
- **Known-in-advance covariates** used directly: price, promo depth, festival proximity, calendar.
- **Poisson loss** for counts (mean-unbiased; bias is −0.9%) and separate **quantile models** for the interval.

![horizon](reports/figures/wape_by_horizon.png)
![segments](reports/figures/wape_by_segment.png)

## From forecast to order quantity

Each Monday, every series is stocked up to a target for the week. Shortages lose 25% margin per unit, and leftovers
cost 2% of price to hold.

| policy | fill rate | units short | units left over | cost (₹) |
|---|---:|---:|---:|---:|
| naive: 4-week average × 1.2 | 96.7% | 13,718 | 103,902 | 4,58,575 |
| model mean | 93.1% | 28,474 | 33,607 | 6,86,696 |
| sum of daily q90 (**wrong**) | 99.96% | 152 | 243,039 | 4,46,593 |
| **model newsvendor (93% service)** | **99.0%** | **4,037** | **115,396** | **3,12,437** |

Two lessons are in that table:
1. **Ordering the mean is expensive** when a lost sale costs 12× more than holding a unit. The right target is
   a quantile set by the **critical ratio** margin / (margin + holding) = 93%.
2. **Quantiles don't add.** Summing seven daily 90th percentiles gives a weekly number far above the weekly
   90th percentile, and over-stocks by 243k units. The weekly quantile is built as
   `mean + z·√(Σ daily variances)`, with each day's variance backed out of its interval.

![inventory](reports/figures/inventory_policies.png)

## Running it

```bash
make backtest   # docker: simulate data, 4-fold backtest -> reports/backtest.json + figures
make predict    # fit on all history, forecast the next 28 days -> reports/forecast_next_28d.csv
make test
```

Locally: `pip install -r requirements.txt && python -m forecast.backtest`.

## Tests

- **no leakage**: perturbing the final 28 days changes no feature on those days
- stockout days are masked from the target
- metric definitions (WAPE, bias, pinball, coverage) on hand-computed cases
- on a 100-series sample, the GBM beats seasonal naive, MASE < 1, quantiles are ordered and coverage is sensible

## Layout

```
forecast/
  data.py       demand + inventory simulator (stockouts)
  features.py   lag / rolling / calendar / price features (all lags >= horizon)
  models.py     global GBM (Poisson + quantile) and baselines
  metrics.py    WAPE, MASE, bias, pinball, coverage
  backtest.py   rolling-origin evaluation, inventory simulation, figures
  predict.py    next-28-day forecast
```
