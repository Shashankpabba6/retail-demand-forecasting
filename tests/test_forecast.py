import numpy as np
import pandas as pd
import pytest

from forecast import data
from forecast.features import FEATURES, HORIZON, add_features
from forecast.metrics import bias, coverage, mase, pinball, wape
from forecast.models import GlobalForecaster, seasonal_naive


@pytest.fixture(scope="module")
def small():
    return data.simulate(seed=3, n_stores=2)


def test_simulation_shapes(small):
    assert small.groupby(["store_id", "item_id"]).ngroups == 100
    assert 0.005 < small.stockout.mean() < 0.15
    assert (small.sales >= 0).all()


def test_features_have_no_leakage(small):
    """Changing the last 28 days of sales must not change any feature on those days."""
    f1 = add_features(small)
    cut = small.date.max() - pd.Timedelta(days=HORIZON)
    altered = small.copy()
    altered.loc[altered.date > cut, "sales"] = 999
    f2 = add_features(altered)
    m = f1.date > cut
    cols = [c for c in FEATURES if c != "category"]
    pd.testing.assert_frame_equal(f1.loc[m, cols].reset_index(drop=True), f2.loc[m, cols].reset_index(drop=True))


def test_stockouts_are_masked(small):
    f = add_features(small)
    assert f.loc[f.stockout, "y"].isna().all()
    assert f.loc[~f.stockout, "y"].notna().all()


def test_metrics():
    y = np.array([10, 0, 10])
    assert wape(y, [10, 0, 10]) == 0
    assert wape(y, [5, 5, 5]) == 15 / 20
    assert bias(y, [12, 0, 12]) == pytest.approx(0.2)
    assert coverage(y, [9, -1, 11], [11, 1, 12]) == pytest.approx(2 / 3)
    assert pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert pinball([10], [12], 0.9) == pytest.approx(0.2)


def test_model_beats_seasonal_naive_and_quantiles_ordered(small):
    f = add_features(small)
    origin = f.date.max() - pd.Timedelta(days=HORIZON)
    train, test = f[f.date <= origin], f[f.date > origin].copy()
    pred = GlobalForecaster(max_iter=150).fit(train).predict(test)
    test = test.join(pred)
    test["snaive"] = seasonal_naive(train, test)
    t = test.dropna(subset=["y", "snaive"])
    assert wape(t.y, t.yhat) < wape(t.y, t.snaive)
    assert (pred.q10 <= pred.q50).all() and (pred.q50 <= pred.q90).all()
    assert 0.6 < coverage(t.y, t.q10, t.q90) < 0.95
    assert mase(t, train, "yhat") < 1
