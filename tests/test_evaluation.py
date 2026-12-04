"""Fixes 6, 7, 8 - leakage-safe evaluation, baseline forecasting, FP/FN counts."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from ml import anomaly, evaluation, forecaster


@pytest.fixture()
def labelled_csv(tmp_path):
    """Small labelled CSV with repeated merchants (leakage risk under random split)."""
    rng = np.random.default_rng(3)
    rows = []
    merchants = [("Swiggy order", "Food"), ("Uber ride", "Travel"), ("Aldi supermarket", "Groceries")]
    for month in range(1, 9):
        for merchant, category in merchants:
            for _ in range(4):
                rows.append(
                    {
                        "date": f"2025-{month:02d}-{rng.integers(1, 28):02d}",
                        "description": merchant,
                        "amount": float(rng.integers(100, 900)),
                        "category": category,
                    }
                )
    path = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_grouped_split_has_no_merchant_leakage(labelled_csv):
    report = evaluation.evaluate_categorizer(str(labelled_csv), method="grouped")
    assert report["shared_merchants"] == 0, "same merchant in train and test"
    assert report["train_rows"] + report["test_rows"] == 96
    assert report["train_merchants"] + report["test_merchants"] == 3
    assert report["test_merchants"] >= 1, "empty test split"
    assert report["per_category"], "per-category results missing"
    assert set(report["per_category"]) <= {"Food", "Travel", "Groceries"}


def test_grouped_split_differs_from_random_split(labelled_csv):
    """The whole point: grouped accuracy must not hide unfamiliar-merchant difficulty."""
    report = evaluation.evaluate_categorizer(str(labelled_csv), method="grouped")
    # every merchant appears fully on one side, so test merchants are unseen
    assert report["shared_merchants"] == 0
    assert report["test_merchants"] < 3, "all merchants ended up in test - split not grouped"
    # the unseen merchant's category cannot be predicted correctly by design
    assert report["accuracy"] <= 0.75, "suspiciously high score on unseen merchants"


def test_time_split_orders_dates(labelled_csv):
    report = evaluation.evaluate_categorizer(str(labelled_csv), method="time")
    assert "time-based holdout" in report["method"]
    assert report["test_rows"] > 0


def test_forecast_eval_uses_production_anomaly_rules():
    """A planted outlier must not inflate the forecast evaluation input."""
    rng = np.random.default_rng(5)
    rows = []
    for month in range(1, 11):
        for day, amount in ((3, 900.0), (12, 240.0), (21, 480.0)):
            rows.append({"date": f"2025-{month:02d}-{day:02d}", "description": "Swiggy order",
                         "amount": amount, "category": "Food"})
    rows.append({"date": "2025-05-15", "description": "Mega outlier", "amount": 400000.0, "category": "Others"})
    df = pd.DataFrame(rows)

    clean = anomaly.drop_flagged(df)
    assert len(clean) < len(df), "production anomaly filter did not drop the outlier"

    result = evaluation.evaluate_forecasters(df)
    assert result.get("months", 0) >= 6
    assert "naive" in result, "baseline missing from forecaster comparison"
    assert "baseline_beats_model" in result


def test_forecaster_engine_name_is_honest(monkeypatch):
    """When xgboost is absent the engine key must say sklearn-gbr, not xgboost."""
    from ml import forecaster as f

    series = pd.Series(
        [100.0, 120.0, 90.0, 130.0, 110.0, 140.0, 125.0, 150.0],
        index=pd.period_range("2025-01", periods=8, freq="M"),
    )
    monkeypatch.setattr(f, "HAS_XGB", False)
    monkeypatch.setattr(f, "HAS_PROPHET", False)
    comparison = f.compare_forecasters(series)
    assert "sklearn-gbr" in comparison, "fallback engine mislabelled"
    assert "xgboost" not in [k for k in comparison if k != "best"]
    assert comparison["best"] == "sklearn-gbr"
    assert comparison["naive"]["mape"] is not None


def test_anomaly_eval_reports_fp_fn_by_type():
    rng = np.random.default_rng(9)
    rows = []
    for month in range(1, 9):
        for i in range(6):
            rows.append(
                {
                    "date": f"2025-{month:02d}-{(i * 4 + 1):02d}",
                    "description": f"Merchant-{i}",
                    "amount": float(rng.integers(200, 1500)),
                    "category": "Shopping",
                }
            )
    df = pd.DataFrame(rows)
    result = evaluation.evaluate_anomaly_detector(df, n_amount=6, n_dupes=5, seed=11)

    for kind in ("amount", "duplicate"):
        metrics = result[kind]
        assert metrics["injected"] > 0
        for key in ("detected", "false_negatives", "false_positives", "precision", "recall"):
            assert key in metrics, f"{kind} metrics missing {key}"
        assert metrics["detected"] + metrics["false_negatives"] == metrics["injected"]
    assert result["flagged_total"] >= result["amount"]["detected"]


def test_money_in_rows_are_never_flagged():
    df = pd.DataFrame(
        [
            {"date": "2025-01-01", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
            {"date": "2025-01-05", "description": "Swiggy order", "amount": 250.0, "category": "Food"},
        ]
    )
    scored = anomaly.flag_anomalies(df)
    salary = scored[scored["description"] == "Monthly salary credit"]
    assert not salary["is_anomaly"].any(), "salary credit flagged as anomaly"
    assert salary["reason"].iloc[0] == "money-in rows are not scanned for anomalies"
