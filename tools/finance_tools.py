"""High-level agent tools: categorize, forecast, detect anomalies, budgets.

Every tool returns a plain dict with a ``tool`` name, an ``ok`` flag and a
short ``summary`` the agent can quote verbatim - the agent never invents
numbers, it only reads them from these payloads.

Read/write discipline:

* categorize / forecast / anomalies / affordability / SQL are read-only
  (affordability never touches budgets - only an explicit "set a budget"
  request does),
* the only write tools are ``create_budget`` (explicit request),
  ``categorize_transactions`` (fills empty categories, never overwrites
  confirmed ones) and ``import_rows``.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from config import (
    INCOME_CATEGORY,
    LOW_CONFIDENCE_THRESHOLD,
    REVIEW_CATEGORIES,
)
from db import (
    classify_transaction_type,
    fetch_transactions,
    fetch_uncategorized,
    upsert_budget,
    update_transaction_category,
)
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


def retrain_categorizer(include_demo: bool = False) -> dict:
    """(Re)train on the committed CSV labels plus every *active* correction.

    Trains with calibration: the persisted confidence is fitted on
    out-of-fold (merchant-grouped) training predictions, so it estimates the
    probability the category is correct rather than a raw model score.
    Superseded corrections (the same description corrected several times)
    are excluded - only the newest label per key is trained on. Set
    ``include_demo=True`` to also fold in the synthetic demo datasets in
    ``data/demo_datasets/``; this is an explicit choice, never a default.
    """
    global _cached_model
    frame = load_training_frame(include_demo=include_demo)
    model = ExpenseCategorizer()
    model.fit_calibrated(frame["description"].tolist(), frame["category"].tolist())
    model.trained_rows = int(len(frame))
    model.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model.training_source = "csv+active-corrections" + ("+demo-datasets" if include_demo else "")
    model.save()
    _cached_model = model
    calibration_note = (
        "confidence is calibrated on out-of-fold predictions"
        if model.calibrated
        else "raw model scores (not enough distinct merchants to calibrate)"
    )
    return {
        "tool": "retrain_categorizer",
        "ok": True,
        "rows": int(len(frame)),
        "trained_at": model.trained_at,
        "source": model.training_source,
        "calibrated": model.calibrated,
        "model_file": str(model_store.model_path(MODEL_FILE)),
        "summary": (
            f"Retrained on {len(frame)} labelled rows "
            f"({model.training_source}, active corrections only) at {model.trained_at}; "
            f"{calibration_note}. "
            "Existing transaction rows are not changed by a retrain."
        ),
    }


# --- categorization ---------------------------------------------------------------


def categorize_transactions_tool() -> dict:
    """Predict categories for every uncategorized row and store them.

    Only rows with ``category IS NULL`` are processed, so user-confirmed
    categories are never overwritten by the model. Money-in rows are handled
    by explicit rules instead of the expense-only model:

    * salary-like descriptions (keywords like 'salary', 'stipend',
      'payout') are stored as ``Income`` from the rule (source 'rule',
      no model score - rules are not model confidence);
    * refund-like descriptions keep the refunded expense category (the model
      guesses the merchant's category, e.g. 'Refund - Aldi supermarket' ->
      Groceries) with ``transaction_type='refund'``;
    * any other money-in row is stored unlabelled and returned for user
      review instead of being silently guessed.
    """
    pending = fetch_uncategorized()
    if not pending:
        return {
            "tool": "categorize_transactions",
            "ok": True,
            "categorized": 0,
            "low_confidence": [],
            "review_inflows": [],
            "summary": "No uncategorized transactions found.",
        }

    model = _get_model()
    low_confidence: list[dict] = []
    review_inflows: list[dict] = []
    for row in pending:
        amount = float(row["amount"])
        if amount < 0:
            description = str(row["description"])
            txn_type = classify_transaction_type(row)
            if txn_type == "income":
                # salary-like money-in: Income from the rule, never an expense
                # category, and no model score is fabricated for it
                update_transaction_category(
                    row["id"], INCOME_CATEGORY, None, 0, source="rule"
                )
                continue
            if txn_type == "refund":
                # refund of a purchase: keep the refunded expense category
                category, confidence = model.predict_one(description)
                confirmed = int(confidence >= LOW_CONFIDENCE_THRESHOLD)
                update_transaction_category(
                    row["id"], category, round(confidence, 4), confirmed, source="model"
                )
                if not confirmed:
                    low_confidence.append(_pending_item(row, category, confidence))
                continue
            # ambiguous money-in: no label, routed to the user for review
            review_inflows.append(_pending_item(row, None, None))
            continue

        category, confidence = model.predict_one(row["description"])
        confirmed = int(confidence >= LOW_CONFIDENCE_THRESHOLD)
        update_transaction_category(
            row["id"], category, round(confidence, 4), confirmed, source="model"
        )
        if not confirmed:
            low_confidence.append(_pending_item(row, category, confidence))

    n = len(pending)
    summary = (
        f"Categorized {n} transactions; {len(low_confidence)} of them "
        f"are below the {LOW_CONFIDENCE_THRESHOLD:.0%} confidence bar and need confirmation."
    )
    if review_inflows:
        summary += (
            f" {len(review_inflows)} money-in row(s) could not be classified as salary "
            "or a refund - they need your review."
        )
    return {
        "tool": "categorize_transactions",
        "ok": True,
        "categorized": n,
        "low_confidence": low_confidence,
        "review_inflows": review_inflows,
        "summary": summary,
    }


def _pending_item(row: dict, category: str | None, confidence: float | None) -> dict:
    """One pending row in the low-confidence / review payloads."""
    return {
        "id": row["id"],
        "date": row["date"],
        "description": row["description"],
        "amount": round(float(row["amount"]), 2),
        "category": category,
        "confidence": round(confidence, 3) if confidence is not None else None,
    }


# --- forecasting --------------------------------------------------------------------


def forecast_spending_tool(category: str | None = None) -> dict:
    """Next-month forecast for the total spend (and per top categories).

    Flagged anomalies (huge planted charges, duplicate charges) are excluded
    from the forecast input with the same ``drop_flagged`` rule the offline
    evaluation uses.
    """
    frame = pd.DataFrame(fetch_transactions())
    if frame.empty or "amount" not in frame.columns:
        return {
            "tool": "forecast_spending",
            "ok": False,
            "summary": "No transactions available - upload data first.",
        }

    clean = anomaly.drop_flagged(frame)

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
    note = (total.get("metrics") or {}).get("note")
    if note:
        summary += f" Reliability: {note}."
    months = total.get("months")
    if months is not None and months < 6:
        summary += (
            f" Based on {months} month(s) of history - treat this as a rough indication."
        )
    return {
        "tool": "forecast_spending",
        "ok": True,
        "total": total,
        "by_category": by_category,
        "summary": summary,
    }


# --- affordability (read-only) ---------------------------------------------------------


def estimate_affordability_tool(amount: float, category: str | None, income: float | None) -> dict:
    """Read-only 'can I afford this?' check. Never creates or changes budgets.

    Compares the purchase price with next month's forecast (anomaly-filtered,
    like every forecast) and the user's stated monthly income. Setting or
    changing a saved budget is a separate, explicit user action.
    """
    try:
        price = float(amount)
    except (TypeError, ValueError):
        return {
            "tool": "estimate_affordability",
            "ok": False,
            "summary": "I could not parse the purchase amount - please state a number.",
        }
    if price <= 0:
        return {
            "tool": "estimate_affordability",
            "ok": False,
            "summary": "The purchase amount must be a positive number.",
        }

    frame = pd.DataFrame(fetch_transactions())
    if frame.empty:
        forecast_point = 0.0
        model = "no-data"
    else:
        clean = anomaly.drop_flagged(frame)
        forecast = forecaster.forecast_next_month(forecaster.monthly_series(clean, None))
        forecast_point = float(forecast["point"])
        model = forecast["model"]

    income_val = float(income) if income else 0.0
    leftover = income_val - forecast_point - price
    verdict = "yes" if leftover >= 0 else "probably not"

    if income_val > 0:
        summary = (
            f"Affordability check (read-only, no budget saved): income {income_val:,.0f} "
            f"- next month forecast {forecast_point:,.0f} ({model}) "
            f"- purchase {price:,.0f} leaves {leftover:,.0f}. Verdict: {verdict}."
        )
    else:
        summary = (
            f"Read-only check: purchase {price:,.0f} vs next month forecast "
            f"{forecast_point:,.0f} ({model}). Set your monthly income in the sidebar "
            "for a full affordability verdict."
        )

    return {
        "tool": "estimate_affordability",
        "ok": True,
        "purchase_amount": price,
        "category": category or "unspecified",
        "income": income_val,
        "forecast_total": forecast_point,
        "leftover": round(leftover, 2),
        "verdict": verdict,
        "read_only": True,
        "summary": summary,
    }


# --- anomalies -----------------------------------------------------------------------


def detect_anomalies_tool() -> dict:
    """Flag suspicious transactions and explain each reason.

    Flags are review signals, not proof of fraud.
    """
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
        f"Found {len(items)} suspicious transaction(s) - review each one; a flag is a "
        "signal, not proof of fraud."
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


def _normalise_category(category: str | None) -> str:
    """Canonical label for a correction / budget write.

    Matches any review category (expense categories plus Income); anything
    else falls back to ``Others``. Income is accepted as a transaction label
    but is never a valid *budget* category.
    """
    if not category:
        return "Others"
    for known in REVIEW_CATEGORIES:
        if known.lower() == str(category).strip().lower():
            return known
    return "Others"


def create_budget_tool(category: str, monthly_limit: float) -> dict:
    """Insert or update the monthly limit for one category.

    Only called when the user explicitly asks to set or change a budget -
    affordability questions use the read-only ``estimate_affordability``.
    Income is not an expense category, so it can never have a budget.
    """
    if str(category).strip().lower() == INCOME_CATEGORY.lower():
        return {
            "tool": "create_budget",
            "ok": False,
            "category": INCOME_CATEGORY,
            "summary": (
                "Income is not an expense category - budgets track spending "
                "limits, so no Income budget was created."
            ),
        }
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
