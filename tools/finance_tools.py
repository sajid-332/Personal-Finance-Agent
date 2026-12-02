"""High-level agent tools: categorize, forecast, detect anomalies, budgets.

Every tool returns a plain dict with a ``tool`` name, an ``ok`` flag and a
short ``summary`` the agent can quote verbatim - the agent never invents
numbers, it only reads them from these payloads.
"""
from __future__ import annotations

import pandas as pd

from config import CATEGORIES, LOW_CONFIDENCE_THRESHOLD
from db import fetch_transactions, fetch_uncategorized, upsert_budget, update_transaction_category
from ml import anomaly, forecaster
from ml import model_store
from ml.categorizer import ExpenseCategorizer, load_training_frame

MODEL_FILE = "categorizer.joblib"
_cached_model: ExpenseCategorizer | None = None


def _get_model() -> ExpenseCategorizer:
    """Load the persisted categorizer, training one on first use."""
    global _cached_model
    if _cached_model is None:
        if model_store.model_exists(MODEL_FILE):
            _cached_model = ExpenseCategorizer.load()
        else:
            retrain_categorizer()
    assert _cached_model is not None
    return _cached_model


def retrain_categorizer() -> dict:
    """(Re)train on the committed CSV labels plus every stored correction."""
    global _cached_model
    frame = load_training_frame()
    model = ExpenseCategorizer()
    model.fit(frame["description"].tolist(), frame["category"].tolist())
    model.save()
    _cached_model = model
    return {
        "tool": "retrain_categorizer",
        "ok": True,
        "rows": len(frame),
        "summary": f"Retrained on {len(frame)} labelled rows (CSV ground truth + corrections).",
    }


# --- categorization ---------------------------------------------------------------


def categorize_transactions_tool() -> dict:
    """Predict categories for every uncategorized row and store them."""
    pending = fetch_uncategorized()
    if not pending:
        return {
            "tool": "categorize_transactions",
            "ok": True,
            "categorized": 0,
            "low_confidence": [],
            "summary": "No uncategorized transactions found.",
        }

    model = _get_model()
    low_confidence: list[dict] = []
    for row in pending:
        category, confidence = model.predict_one(row["description"])
        confirmed = int(confidence >= LOW_CONFIDENCE_THRESHOLD)
        update_transaction_category(row["id"], category, round(confidence, 4), confirmed)
        if not confirmed:
            low_confidence.append(
                {
                    "id": row["id"],
                    "date": row["date"],
                    "description": row["description"],
                    "amount": round(float(row["amount"]), 2),
                    "category": category,
                    "confidence": round(confidence, 3),
                }
            )

    n = len(pending)
    return {
        "tool": "categorize_transactions",
        "ok": True,
        "categorized": n,
        "low_confidence": low_confidence,
        "summary": (
            f"Categorized {n} transactions; {len(low_confidence)} of them "
            f"are below the {LOW_CONFIDENCE_THRESHOLD:.0%} confidence bar and need confirmation."
        ),
    }


# --- forecasting --------------------------------------------------------------------


def _frame_without_anomalies(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop flagged anomalies so forecasts see the regular spending pattern."""
    if frame.empty:
        return frame
    scored = anomaly.flag_anomalies(frame)
    return frame[~scored["is_anomaly"].to_numpy()]


def forecast_spending_tool(category: str | None = None) -> dict:
    """Next-month forecast for the total spend (and per top categories)."""
    frame = pd.DataFrame(fetch_transactions())
    if frame.empty or "amount" not in frame.columns:
        return {
            "tool": "forecast_spending",
            "ok": False,
            "summary": "No transactions available - upload data first.",
        }

    # Flagged anomalies (huge planted charges, duplicates) would poison the
    # monthly totals - exclude them from the forecast input, not from history.
    clean = _frame_without_anomalies(frame)

    total = forecaster.forecast_next_month(forecaster.monthly_series(clean, None))

    by_category: dict[str, dict] = {}
    if category:
        series = forecaster.monthly_series(clean, category)
        by_category[category] = forecaster.forecast_next_month(series)
    else:
        top = clean["category"].dropna().value_counts().head(6).index
        for cat in top:
            series = forecaster.monthly_series(clean, cat)
            if len(series) >= 4:
                by_category[cat] = {
                    "point": forecaster.forecast_next_month(series)["point"]
                }

    summary = (
        f"Next month forecast: {total['point']:,.0f} "
        f"(range {total['low']:,.0f} - {total['high']:,.0f}) using the {total['model']} model."
    )
    return {
        "tool": "forecast_spending",
        "ok": True,
        "total": total,
        "by_category": by_category,
        "summary": summary,
    }


# --- anomalies -----------------------------------------------------------------------


def detect_anomalies_tool() -> dict:
    """Flag suspicious transactions and explain each reason."""
    frame = pd.DataFrame(fetch_transactions())
    if frame.empty or "amount" not in frame.columns:
        return {
            "tool": "detect_anomalies",
            "ok": False,
            "summary": "No transactions to check.",
        }

    scored = anomaly.flag_anomalies(frame)
    hits = scored[scored["is_anomaly"]].sort_values("amount", ascending=False)
    items = []
    for _, row in hits.iterrows():
        items.append(
            {
                "id": int(row["id"]) if "id" in row and pd.notna(row["id"]) else None,
                "date": str(row["date"])[:10],
                "description": str(row["description"]),
                "amount": round(float(row["amount"]), 2),
                "category": row.get("category"),
                "reason": row["reason"],
            }
        )
    summary = (
        f"Found {len(items)} suspicious transaction(s)."
        if items
        else "No suspicious transactions found."
    )
    return {
        "tool": "detect_anomalies",
        "ok": True,
        "count": len(items),
        "items": items[:20],
        "summary": summary,
    }


# --- budgets --------------------------------------------------------------------------


def create_budget_tool(category: str, monthly_limit: float) -> dict:
    """Insert or update the monthly limit for one category."""
    category = _normalise_category(category)
    try:
        amount = float(monthly_limit)
    except (TypeError, ValueError):
        raise ValueError("Monthly limit must be a number.")
    if amount <= 0:
        raise ValueError("Monthly limit must be positive.")

    upsert_budget(category, amount)
    return {
        "tool": "create_budget",
        "ok": True,
        "category": category,
        "monthly_limit": amount,
        "summary": f"Monthly limit for {category} set to {amount:,.0f}.",
    }


def _normalise_category(category: str | None) -> str:
    if not category:
        return "Others"
    for known in CATEGORIES:
        if known.lower() == str(category).strip().lower():
            return known
    return "Others"
