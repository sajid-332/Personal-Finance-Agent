"""Spending forecaster: Prophet vs XGBoost with automatic model selection.

Each monthly series is evaluated with walk-forward validation (MAPE / RMSE)
over the last ``FORECAST_VALIDATION_MONTHS`` months and the better model is
used for the next-month prediction. A naive baseline (repeat the previous
month) is always reported next to the models so the user can see when the
fancy model is not actually better. Prophet and XGBoost are optional
imports; without xgboost the module degrades to sklearn's GradientBoosting
and every report says ``sklearn-gbr`` - it is never labelled "XGBoost".
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from config import FORECAST_VALIDATION_MONTHS

logger = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency
    from prophet import Prophet

    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False

try:  # pragma: no cover - optional dependency
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from sklearn.ensemble import GradientBoostingRegressor  # fallback when xgboost is missing


def gb_engine_name() -> str:
    """Actual engine behind XGBForecaster: 'xgboost' or 'sklearn-gbr'."""
    return "xgboost" if HAS_XGB else "sklearn-gbr"


# --- series preparation ---------------------------------------------------------


def monthly_series(df: pd.DataFrame, category: str | None = None) -> pd.Series:
    """Aggregate transactions into a monthly-total Series indexed by Period.

    Missing months are filled with 0.0 so the lag features stay aligned.
    """
    if df.empty:
        return pd.Series(dtype=float)
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if category is not None:
        frame = frame[frame["category"] == category]
    frame = frame[frame["amount"] > 0]
    if frame.empty:
        return pd.Series(dtype=float)
    frame["month"] = frame["date"].dt.to_period("M")
    totals = frame.groupby("month")["amount"].sum().sort_index()
    # Drop the still-running month: a 2-day-old December would look like a
    # spending collapse and poison every lag feature.
    running_month = pd.Timestamp.today().to_period("M")
    totals = totals[totals.index < running_month]
    if totals.empty:
        return pd.Series(dtype=float)
    full_index = pd.period_range(totals.index.min(), totals.index.max(), freq="M")
    return totals.reindex(full_index).fillna(0.0)


def make_lag_frame(series: pd.Series) -> pd.DataFrame:
    """Lag-1/2/3, rolling mean and calendar-month features.

    Deliberately no trend feature: tree models cannot extrapolate on a
    monotone ``month_index`` at prediction time, which wrecks the forecast.
    """
    frame = pd.DataFrame({"y": series.values})
    frame["lag_1"] = frame["y"].shift(1)
    frame["lag_2"] = frame["y"].shift(2)
    frame["lag_3"] = frame["y"].shift(3)
    frame["roll_mean_3"] = frame["y"].shift(1).rolling(3).mean()
    frame["calendar_month"] = [p.month for p in series.index]
    return frame.dropna().reset_index(drop=True)


# --- model wrappers ---------------------------------------------------------------


class XGBForecaster:
    """Gradient-boosted regressor on lag features (XGBoost when available)."""

    def __init__(self) -> None:
        if HAS_XGB:
            self.model = XGBRegressor(
                n_estimators=300, max_depth=3, learning_rate=0.08, subsample=0.9
            )
            self.engine = "xgboost"
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=300, max_depth=3, learning_rate=0.08
            )
            self.engine = "sklearn-gbr"
        self.feature_names_: list[str] = []

    def fit(self, series: pd.Series) -> "XGBForecaster":
        frame = make_lag_frame(series)
        X = frame.drop(columns="y")
        self.feature_names_ = list(X.columns)
        self.model.fit(X, frame["y"])
        return self

    def predict_next(self, series: pd.Series) -> float:
        """Predict the value of the month after ``series`` ends."""
        last = series.index[-1]
        features = {
            "lag_1": series.iloc[-1],
            "lag_2": series.iloc[-2],
            "lag_3": series.iloc[-3],
            "roll_mean_3": float(series.iloc[-3:].mean()),
            "calendar_month": (last.month % 12) + 1,
        }
        row = pd.DataFrame([features])[self.feature_names_]
        return float(self.model.predict(row)[0])


# --- walk-forward evaluation --------------------------------------------------------


def _predict_one(series: pd.Series, kind: str) -> dict | None:
    """Fit on ``series`` and predict the next month; returns point/low/high."""
    if kind == "prophet":
        if not HAS_PROPHET or len(series) < 3:
            return None
        model = Prophet(
            yearly_seasonality=len(series) >= 12,
            weekly_seasonality=False,
            daily_seasonality=False,
        )
        model.fit(pd.DataFrame({"ds": series.index.to_timestamp(), "y": series.values}))
        future = model.make_future_dataframe(periods=1, freq="MS")
        forecast = model.predict(future).iloc[-1]
        return {
            "point": float(forecast["yhat"]),
            "low": float(forecast["yhat_lower"]),
            "high": float(forecast["yhat_upper"]),
        }
    if len(series) < 4:
        return None
    model = XGBForecaster().fit(series)
    return {"point": model.predict_next(series), "low": None, "high": None}


def _score_steps(errors: list[tuple[float, float]]) -> dict:
    """MAPE/RMSE from (actual, prediction) pairs.

    Months with an actual of 0 are excluded from MAPE (percentage error is
    undefined at zero and would explode the metric) but stay in RMSE; the
    result notes how many months were skipped.
    """
    nonzero = [(a, p) for a, p in errors if abs(a) > 1e-9]
    mape = (
        round(100 * float(np.mean([abs(a - p) / abs(a) for a, p in nonzero])), 2)
        if nonzero
        else None
    )
    rmse = round(math.sqrt(float(np.mean([(a - p) ** 2 for a, p in errors]))), 2)
    skipped = len(errors) - len(nonzero)
    note = f"{skipped} zero-actual month(s) excluded from MAPE" if skipped else None
    return {"mape": mape, "rmse": rmse, **({"note": note} if note else {})}


def _walk_forward(series: pd.Series, kind: str) -> dict:
    """Hold out the last N months and score one-step-ahead predictions."""
    holdout = FORECAST_VALIDATION_MONTHS
    if len(series) < holdout + 4:
        return {"mape": None, "rmse": None, "note": "not enough history"}
    errors: list[tuple[float, float]] = []
    for cut in range(len(series) - holdout, len(series)):
        prediction = _predict_one(series.iloc[:cut], kind)
        if prediction is None:
            return {"mape": None, "rmse": None, "note": "model unavailable"}
        errors.append((float(series.iloc[cut]), float(prediction["point"])))
    return _score_steps(errors)


def _walk_forward_naive(series: pd.Series) -> dict:
    """Same holdout as the models, scored with a naive 'repeat last month'."""
    holdout = FORECAST_VALIDATION_MONTHS
    if len(series) < holdout + 2:
        return {"mape": None, "rmse": None, "note": "not enough history"}
    errors: list[tuple[float, float]] = []
    for cut in range(len(series) - holdout, len(series)):
        errors.append((float(series.iloc[cut]), float(series.iloc[cut - 1])))
    return _score_steps(errors)


def compare_forecasters(series: pd.Series) -> dict:
    """MAPE/RMSE per available model plus the naive baseline and the winner.

    ``best`` only considers the real models; the naive baseline is reported
    next to them (``naive`` key) so reports can say honestly when a simple
    'repeat last month' would have been as good or better. The engine name
    is the *actual* engine (``sklearn-gbr`` when xgboost is not installed).
    """
    engine = gb_engine_name()
    results: dict[str, dict] = {}
    if HAS_PROPHET:
        results["prophet"] = _walk_forward(series, "prophet")
    results[engine] = _walk_forward(series, "xgboost")
    results["naive"] = _walk_forward_naive(series)

    scored = {
        k: v
        for k, v in results.items()
        if k != "naive" and v.get("mape") is not None
    }
    if scored:
        results["best"] = min(scored, key=lambda k: scored[k]["mape"])
    else:
        results["best"] = engine if engine in results else "prophet"
    naive = results.get("naive", {})
    results["baseline_beats_model"] = bool(
        naive.get("mape") is not None
        and scored
        and naive["mape"] <= min(v["mape"] for v in scored.values())
    )
    return results


def forecast_next_month(series: pd.Series) -> dict:
    """Next-month forecast with an interval, using the best available model.

    Short or sparse histories are labelled explicitly instead of pretending
    the number is reliable.
    """
    if len(series) < 4:
        base = float(series.mean()) if len(series) else 0.0
        return {
            "point": round(base, 2),
            "low": round(0.9 * base, 2),
            "high": round(1.1 * base, 2),
            "model": "naive-mean",
            "months": int(len(series)),
            "metrics": {"note": "simple average - need 4+ months for the real models"},
        }
    comparison = compare_forecasters(series)
    best = comparison["best"]
    prediction = _predict_one(series, best)
    assert prediction is not None  # best was chosen from a model that can predict
    point = prediction["point"]
    low, high = prediction.get("low"), prediction.get("high")
    if low is None or high is None:
        spread = comparison.get(best, {}).get("rmse") or max(abs(point) * 0.1, 1.0)
        low, high = point - 1.28 * spread, point + 1.28 * spread  # ~80% interval
    metrics = dict(comparison.get(best, {}))
    if len(series) < 6:
        metrics["note"] = f"only {len(series)} months of history - treat with caution"
    if comparison.get("baseline_beats_model"):
        metrics["note"] = (metrics.get("note", "") + " naive baseline is as good or better").strip()
    return {
        "point": round(float(point), 2),
        "low": round(float(low), 2),
        "high": round(float(high), 2),
        "model": best,
        "months": int(len(series)),
        "metrics": metrics,
    }
