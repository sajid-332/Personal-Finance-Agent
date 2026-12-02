"""Offline evaluation harness for all three ML components.

* Categorizer  - accuracy, macro F1, confusion matrix (baseline split).
* Forecaster   - MAPE / RMSE comparison between Prophet and XGBoost.
* Anomaly      - precision / recall against injected oversized charges.

Run as a CLI with:  ``python -m ml.evaluation``
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

from config import RAW_CSV_PATH
from ml import anomaly, forecaster
from ml.categorizer import ExpenseCategorizer, load_training_frame


def evaluate_categorizer(csv_path: str | None = None, seed: int = 42) -> dict:
    """Train the baseline on 80% of the labelled rows and score the other 20%."""
    frame = load_training_frame(csv_path)
    train, test = train_test_split(
        frame, test_size=0.2, stratify=frame["category"], random_state=seed
    )
    model = ExpenseCategorizer().fit(train["description"].tolist(), train["category"].tolist())
    return model.evaluate(test["description"].tolist(), test["category"].tolist())


def evaluate_forecasters(df: pd.DataFrame, category: str | None = None) -> dict:
    """MAPE / RMSE per model for one series (or the spend total when None)."""
    series = forecaster.monthly_series(df, category)
    if len(series) < 6:
        return {"note": "need 6+ months of history for a fair comparison"}
    return forecaster.compare_forecasters(series)


def evaluate_anomaly_detector(df: pd.DataFrame, n_inject: int = 15, seed: int = 7) -> dict:
    """Inject oversized charges, flag everything and measure precision/recall."""
    if df.empty:
        return {"precision": 0.0, "recall": 0.0, "note": "no transactions"}
    rng = np.random.default_rng(seed)
    injected = df.sample(n=min(n_inject, len(df)), random_state=seed).copy()
    injected["amount"] = injected["amount"] * rng.uniform(8.0, 20.0, size=len(injected))
    injected["description"] = "INJECTED-" + injected["description"].astype(str)
    combined = pd.concat([df, injected], ignore_index=True)

    scored = anomaly.flag_anomalies(combined)
    y_true = combined["description"].str.startswith("INJECTED-")
    y_pred = scored["is_anomaly"].astype(bool)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "injected": int(y_true.sum()),
        "flagged": int(y_pred.sum()),
    }


def load_transaction_frame() -> pd.DataFrame:
    """Prefer the live database; fall back to the committed CSV."""
    from db import fetch_transactions

    rows = fetch_transactions()
    if rows:
        return pd.DataFrame(rows)
    return pd.read_csv(RAW_CSV_PATH)


def main() -> None:
    df = load_transaction_frame()
    print("=" * 60)
    print("1) Categorizer (TF-IDF + Logistic Regression baseline)")
    report = evaluate_categorizer()
    print(f"   accuracy : {report['accuracy']:.3f}")
    print(f"   macro F1 : {report['macro_f1']:.3f}")
    print(report["confusion_matrix"].to_string())

    print("=" * 60)
    print("2) Forecaster comparison (walk-forward MAPE / RMSE)")
    print(f"   total      : {evaluate_forecasters(df)}")
    for cat in df["category"].dropna().unique()[:3]:
        print(f"   {cat:<11}: {evaluate_forecasters(df, cat)}")

    print("=" * 60)
    print("3) Anomaly detector (precision / recall on injected charges)")
    print(f"   {evaluate_anomaly_detector(df)}")


if __name__ == "__main__":
    main()
