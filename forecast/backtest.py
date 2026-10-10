"""Rolling-origin backtest + reports.

    python -m forecast.backtest            # 4 folds x 28 days
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data  # noqa: E402
from .features import FEATURES, HORIZON, add_features  # noqa: E402
from .metrics import bias, coverage, mase, pinball, wape  # noqa: E402
from .models import GlobalForecaster, mean_same_weekday, seasonal_naive  # noqa: E402

log = logging.getLogger("backtest")
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9.5})


def origins(df: pd.DataFrame, folds: int) -> list[pd.Timestamp]:
    last = df["date"].max()
    return [last - pd.Timedelta(days=HORIZON * k) for k in range(folds, 0, -1)]


def run_fold(feat: pd.DataFrame, origin: pd.Timestamp, max_iter: int) -> pd.DataFrame:
    train = feat[feat["date"] <= origin]
    test = feat[(feat["date"] > origin) & (feat["date"] <= origin + pd.Timedelta(days=HORIZON))].copy()
    model = GlobalForecaster(max_iter=max_iter).fit(train)
    test = test.join(model.predict(test))
    test["snaive"] = seasonal_naive(train, test)
    test["mean4"] = mean_same_weekday(train, test)
    test["origin"] = origin
    test["h"] = (test["date"] - origin).dt.days
    return test, model, train


def score(test: pd.DataFrame, train: pd.DataFrame) -> dict:
    t = test.dropna(subset=["y"])        # stockout days are censored -> not scored
    out = {}
    for col in ("snaive", "mean4", "yhat"):
        tt = t.dropna(subset=[col])
        out[col] = {"wape": wape(tt.y, tt[col]), "bias": bias(tt.y, tt[col]), "mase": mase(tt, train, col)}
    out["intervals"] = {
        "coverage_80": coverage(t.y, t.q10, t.q90),
        "pinball_q10": pinball(t.y, t.q10, 0.1), "pinball_q50": pinball(t.y, t.q50, 0.5),
        "pinball_q90": pinball(t.y, t.q90, 0.9),
    }
    # accuracy is much better once you aggregate - that's the level most planning happens at
    wk = t.assign(week=t.date.dt.to_period("W")).groupby(["store_id", "category", "week"], observed=True)[["y", "yhat"]].sum()
    out["store_category_week_wape"] = wape(wk.y, wk.yhat)
    return out


def inventory_sim(test: pd.DataFrame, holding_pct=0.02, margin_pct=0.25) -> pd.DataFrame:
    """Weekly order-up-to policy per series on the last fold. Each Monday we stock up to the
    policy's number for the coming week; every unit short loses margin, every unit left over
    costs holding. (Demand = observed sales, which slightly understates true demand.)

    Daily quantiles don't add up: the sum of seven daily 90th percentiles is far above the
    weekly 90th percentile. So the weekly quantile is built as mean + z * sqrt(sum of daily
    variances), with each day's sd backed out of its 80% interval, and z from the newsvendor
    critical ratio margin / (margin + holding)."""
    from scipy.stats import norm

    t = test.copy()
    t["week"] = t["date"].dt.to_period("W")
    t["sd"] = (t["q90"] - t["q10"]) / (2 * norm.ppf(0.9))
    t["var"] = t["sd"] ** 2
    g = t.groupby(["store_id", "item_id", "week"])
    wk = g.agg(demand=("sales", "sum"), price=("price", "mean"), q90=("q90", "sum"),
               yhat=("yhat", "sum"), var=("var", "sum"), mean4=("mean4", "sum"))
    cr = margin_pct / (margin_pct + holding_pct)
    z = norm.ppf(cr)
    policies = {
        "naive: 4-wk avg x 1.2": wk["mean4"] * 1.2,
        "model mean": wk["yhat"],
        "sum of daily q90 (wrong)": wk["q90"],
        f"model newsvendor (service {cr:.0%})": wk["yhat"] + z * np.sqrt(wk["var"]),
    }
    rows = []
    for name, stock in policies.items():
        stock = np.ceil(stock.fillna(0))
        short = (wk.demand - stock).clip(lower=0)
        over = (stock - wk.demand).clip(lower=0)
        cost = (short * wk.price * margin_pct).sum() + (over * wk.price * holding_pct).sum()
        rows.append({"policy": name, "fill_rate": 1 - short.sum() / wk.demand.sum(),
                     "units_short": int(short.sum()), "units_left_over": int(over.sum()),
                     "cost_inr": round(float(cost), 0)})
    return pd.DataFrame(rows)


def plots(all_test: pd.DataFrame, history: pd.DataFrame, fold_scores: list[dict], sim: pd.DataFrame):
    FIG.mkdir(parents=True, exist_ok=True)
    # 1. example series with intervals
    last = all_test[all_test.origin == all_test.origin.max()]
    ex = last.groupby(["store_id", "item_id"]).y.sum().sort_values().index[len(last.groupby(["store_id", "item_id"])) // 2]
    s = last[(last.store_id == ex[0]) & (last.item_id == ex[1])]
    h = history[(history.store_id == ex[0]) & (history.item_id == ex[1]) &
                (history.date > s.date.min() - pd.Timedelta(days=56)) & (history.date < s.date.min())]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(h.date, h.sales, color="#555", lw=1, label="history")
    ax.plot(s.date, s.sales, color="#555", lw=1, ls=":", label="actual")
    ax.fill_between(s.date, s.q10, s.q90, color="#4c72b0", alpha=0.2, label="80% interval")
    ax.plot(s.date, s.yhat, color="#4c72b0", lw=2, label="forecast")
    so = s[s.stockout]
    ax.scatter(so.date, so.sales, color="#c44e52", zorder=3, s=18, label="stockout (censored)")
    ax.set_title(f"Store {ex[0]}, item {ex[1]}: 28-day forecast")
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "example_forecast.png"); plt.close(fig)

    # 2. WAPE by horizon
    t = all_test.dropna(subset=["y"])
    by_h = t.groupby("h").apply(lambda g: pd.Series({c: wape(g.y, g[c].fillna(0)) for c in ("snaive", "mean4", "yhat")}))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for c, lab, col in [("snaive", "seasonal naive", "#999"), ("mean4", "4-week same-weekday mean", "#dd8452"),
                        ("yhat", "global GBM", "#4c72b0")]:
        ax.plot(by_h.index, by_h[c] * 100, label=lab, color=col)
    ax.set(xlabel="days ahead", ylabel="WAPE (%)", title="Error by forecast horizon (all folds)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "wape_by_horizon.png"); plt.close(fig)

    # 3. WAPE by category and promo vs not
    t = t.assign(on_promo=np.where(t.promo_pct > 0, "promo", "no promo"))
    seg = t.groupby(["category", "on_promo"], observed=True).apply(
        lambda g: pd.Series({"model": wape(g.y, g.yhat), "naive": wape(g.y, g.mean4.fillna(0))})).unstack()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cats = seg.index.tolist()
    x = np.arange(len(cats))
    w = 0.2
    for i, (col, lab, c) in enumerate([(("naive", "no promo"), "naive, no promo", "#ccc"),
                                       (("naive", "promo"), "naive, promo", "#999"),
                                       (("model", "no promo"), "GBM, no promo", "#9bb5d6"),
                                       (("model", "promo"), "GBM, promo", "#4c72b0")]):
        ax.bar(x + (i - 1.5) * w, seg[col] * 100, w, label=lab, color=c)
    ax.set_xticks(x, cats)
    ax.set(ylabel="WAPE (%)", title="WAPE by category: the naive baseline degrades on promo days, the GBM doesn't")
    ax.set_ylim(0, max(seg.max()) * 100 * 1.12)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "wape_by_segment.png"); plt.close(fig)

    # 4. inventory sim
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(sim.policy, sim.cost_inr / 1000, color=["#999", "#9bb5d6", "#dd8452", "#4c72b0"])
    for i, r in sim.iterrows():
        ax.text(r.cost_inr / 1000, i, f"  fill {r.fill_rate:.1%}", va="center", fontsize=8)
    ax.set(xlabel="lost margin + holding cost (₹ thousands, last 28 days)", title="Inventory policy simulation")
    fig.tight_layout(); fig.savefig(FIG / "inventory_policies.png"); plt.close(fig)



def main(folds: int = 4, max_iter: int = 400):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    raw = data.load(ROOT / "data" / "sales.parquet")
    t0 = time.time()
    feat = add_features(raw)
    log.info("features: %d rows x %d cols in %.0fs", len(feat), len(FEATURES), time.time() - t0)

    tests, fold_scores = [], []
    for o in origins(feat, folds):
        t0 = time.time()
        test, model, train = run_fold(feat, o, max_iter)
        sc = score(test, train)
        sc["origin"] = str(o.date())
        fold_scores.append(sc)
        tests.append(test)
        log.info("fold %s: WAPE snaive %.3f | mean4 %.3f | GBM %.3f  (cov80 %.2f, %.0fs)", o.date(),
                 sc["snaive"]["wape"], sc["mean4"]["wape"], sc["yhat"]["wape"], sc["intervals"]["coverage_80"],
                 time.time() - t0)
    all_test = pd.concat(tests)
    sim = inventory_sim(tests[-1])
    plots(all_test, raw, fold_scores, sim)

    def avg(path):
        vals = [f for f in fold_scores]
        for p in path:
            vals = [v[p] for v in vals]
        return float(np.mean(vals))

    summary = {
        "folds": [s["origin"] for s in fold_scores],
        "horizon_days": HORIZON,
        "mean_over_folds": {
            m: {k: round(avg([m, k]), 4) for k in ("wape", "bias", "mase")} for m in ("snaive", "mean4", "yhat")
        },
        "intervals": {k: round(avg(["intervals", k]), 4) for k in fold_scores[0]["intervals"]},
        "store_category_week_wape": round(avg(["store_category_week_wape"]), 4),
        "inventory_sim_last_fold": sim.to_dict(orient="records"),
        "per_fold": fold_scores,
    }
    (ROOT / "reports" / "backtest.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("mean_over_folds", "intervals", "store_category_week_wape")}, indent=2))
    print(sim.to_string(index=False))


if __name__ == "__main__":
    main()
