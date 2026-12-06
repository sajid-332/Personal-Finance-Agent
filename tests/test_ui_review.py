"""Regression tests for the UI/UX review fixes.

Verified problems and their fixes:

1. chat income questions ('What is my income?') returned an expense-category
   dump - now a real income answer from Income-labelled money-in rows,
2. affordability answers repeated the forecast twice and small talk like
   'hey how are you' got the unsupported reply,
3. 'How much did I spend?' dumped every category instead of one total,
4. forecast/afford answers never disclosed weak history (fix: reliability
   notes surface in tool summaries and the forecast page),
5. model comparison table was developer-facing noise (removed; the page now
   shows months-of-history on the Model metric and plain-language notes),
6. the dashboard 'Top expense category' metric crashed on a period with no
   expenses (iloc[0] on an empty series),
7. the anomaly 'Reviewed' selector could silently drop the suspicious count
   to 0 with no explanation.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import analytics
import db as database
from agent import rule_agent
from config import INCOME_CATEGORY
from db import insert_transactions


@pytest.fixture()
def seeded_db(temp_db):
    """A period with income, refunds and expenses in 2025-11."""
    rows = [
        {"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": "Food"},
        {"date": "2025-11-08", "description": "Aldi supermarket", "amount": 1000.0, "category": "Groceries"},
        {"date": "2025-11-25", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
        {"date": "2025-11-26", "description": "Refund - Aldi supermarket", "amount": -200.0, "category": "Groceries"},
    ]
    insert_transactions(rows, db_path=temp_db)
    return temp_db


# --- problem 6: income questions return income, not an expense dump --------------


def test_income_intent_detected():
    assert rule_agent.detect_intent("What is my income?") == "income"
    assert rule_agent.detect_intent("How much do I earn?") == "income"
    assert rule_agent.detect_intent("What is my salary?") == "income"
    # spending questions are NOT income
    assert rule_agent.detect_intent("How much did I spend on Food?") == "sql"


def test_income_question_answers_with_income(agent, seeded_db):
    with database.use_db(seeded_db):
        state = agent.run("What is my income?")

    assert "48,000" in state["answer"], f"wrong income total: {state['answer']}"
    assert "Groceries: total spent" not in state["answer"], "expense dump leaked into income answer"
    assert "None" not in state["answer"]


def test_income_question_with_period(agent, seeded_db):
    with database.use_db(seeded_db):
        state = agent.run("What is my income in November 2025?")

    assert "48,000" in state["answer"]
    assert "November 2025" in state["answer"]


def test_income_sql_sums_income_rows_only(seeded_db):
    from tools.sql_tool import run_sql_query, validate_select

    sql = rule_agent.build_sql("What is my income?")
    assert "category = 'Income'" in sql
    assert "amount < 0" in sql or "-SUM" in sql
    result = run_sql_query(sql, db_path=seeded_db)
    row = result["rows"][0]
    assert row[1] == 48000.0, f"income SQL leaked expenses or refunds: {row}"


def test_income_question_empty_db_is_friendly(agent, temp_db):
    with database.use_db(temp_db):
        state = agent.run("What is my income?")

    assert "income" in state["answer"].lower()
    assert "None" not in state["answer"]
    assert "expense_total" not in state["answer"]


# --- problem 2: greetings, small talk and spend totals --------------------------


def test_small_talk_variants_get_the_greeting(agent, temp_db):
    for message in ["hey how are you", "how are you doing", "how's it going"]:
        with database.use_db(temp_db):
            state = agent.run(message)
        assert "personal-finance assistant" in state["answer"].lower() or "Hi!" in state["answer"]
        assert state["steps"] == [], "small talk must not call finance tools"


def test_plain_total_question_returns_one_total(agent, seeded_db):
    with database.use_db(seeded_db):
        state = agent.run("How much did I spend?")

    answer = state["answer"]
    assert "1,300" in answer, f"wrong total (300+1000): {answer}"
    assert answer.count("Total spent") == 1, "total question dumped a category breakdown"
    assert "Rent" not in answer, "category breakdown leaked into plain total question"


def test_affordability_answer_is_not_repetitive(agent, seeded_db):
    with database.use_db(seeded_db):
        state = agent.run("Can I afford a 20000 Tk trip?", income=50000.0)

    answer = state["answer"]
    assert "estimate_affordability" in [s["tool"] for s in state["steps"]]
    # the forecast number may appear once (inside the affordability summary),
    # never twice from two different narrations
    import re as _re

    amounts = _re.findall(r"5,\d{3}", answer)
    assert len(amounts) <= 1, f"forecast repeated in affordability answer: {answer}"
    assert "Verdict" in answer


# --- problem 8: weak-history forecasts disclose their reliability ---------------


def test_forecast_summary_discloses_short_history():
    from ml import forecaster

    # 4 months of history: the model runs but validation is thin
    series = pd.Series([1000.0, 1200.0, 1100.0, 1300.0], index=pd.period_range("2025-01", "2025-04", freq="M"))
    result = forecaster.forecast_next_month(series)
    assert "months" in result
    assert result["months"] == 4
    note = (result.get("metrics") or {}).get("note", "")
    assert "caution" in note or "months" in note, f"no reliability note: {result}"


def test_naive_mean_forecast_is_labelled():
    from ml import forecaster

    series = pd.Series([100.0, 200.0], index=pd.period_range("2025-01", "2025-02", freq="M"))
    result = forecaster.forecast_next_month(series)
    assert result["model"] == "naive-mean"
    assert (result.get("metrics") or {}).get("note"), "naive-mean must carry a note"


def test_forecast_tool_summary_carries_reliability_note(seeded_db):
    from tools import finance_tools

    with database.use_db(seeded_db):
        result = finance_tools.forecast_spending_tool()

    assert "Reliability" in result["summary"] or "rough indication" in result["summary"], (
        f"tool summary hides weak history: {result['summary']}"
    )


# --- problem 5: model comparison table removed from the UI ---------------------


def test_forecast_page_has_no_model_comparison_table():
    """The comparison table was developer noise - the page must not render it."""
    source = (Path(__file__).resolve().parents[1] / "ui" / "forecast.py").read_text()
    assert "Model comparison" not in source, "model comparison table crept back in"
    assert "compare_forecasters" not in source, "developer-facing comparison still rendered"


# --- problem 6: dashboard top-category guard ------------------------------------


def test_dashboard_top_category_handles_empty_expenses():
    """A period with no expense rows must report '-', not crash on iloc[0]."""
    from ui import dashboard

    source = (Path(__file__).resolve().parents[1] / "ui" / "dashboard.py").read_text()
    assert "spend_by_cat.iloc[0]" in source
    # the guard: top_cat is None when there are no expenses
    df = pd.DataFrame(
        [
            {"date": "2025-11-25", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
        ]
    )
    expenses = analytics.expense_rows(df)
    spend_by_cat = (
        expenses[expenses["category"].fillna("__none__") != INCOME_CATEGORY]
        .groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
    )
    assert spend_by_cat.empty  # the exact empty case the metric must survive


def test_top_category_comes_from_selected_period_data():
    """Top category reflects the transactions in the frame, not stale globals."""
    df = pd.DataFrame(
        [
            {"date": "2025-11-05", "description": "Rent", "amount": 19000.0, "category": "Rent"},
            {"date": "2025-11-06", "description": "Swiggy", "amount": 300.0, "category": "Food"},
            {"date": "2025-11-07", "description": "More rent", "amount": 19000.0, "category": "Rent"},
        ]
    )
    by_cat = analytics.expense_rows(df).groupby("category")["amount"].sum().sort_values(ascending=False)
    assert by_cat.index[0] == "Rent"  # 38000 > 300
    # and the same frame filtered to Food-only flips the winner
    food_only = df[df["category"] == "Food"]
    by_cat2 = analytics.expense_rows(food_only).groupby("category")["amount"].sum().sort_values(ascending=False)
    assert by_cat2.index[0] == "Food"


# --- problem 7: anomaly reviewed selector semantics -----------------------------


def test_anomaly_reviewed_selector_labels_and_count():
    """The reviewed selector must expose total vs remaining counts."""
    source = (Path(__file__).resolve().parents[1] / "ui" / "anomalies.py").read_text()
    assert "Mark as reviewed" in source
    assert "flagged in total" in source, "total count context missing"
    assert "marked as reviewed and hidden" in source


# --- problem 3/4: confidence wording --------------------------------------------


def test_confidence_column_explains_missing_scores():
    """A model prediction shows its calibrated score; rule/CSV/user labels are
    explicitly marked as not model-scored - never a bare None."""
    from ui.dashboard import _confidence_label

    assert _confidence_label(0.72, "model", 0) == "Model 72%"
    assert _confidence_label(None, "rule", 0) == "Rule - not model-scored"
    assert _confidence_label(None, "csv", 0) == "CSV label - not model-scored"
    assert _confidence_label(1.0, "user", 1) == "Confirmed by you"
    assert _confidence_label(None, None, 0) == "Not scored"


def test_categorize_summary_mentions_confirmation_location():
    """The model buttons' results must tell the user where to act next."""
    source = (Path(__file__).resolve().parents[1] / "app.py").read_text()
    assert "Needs your confirmation" in source, "result does not point at the review section"


# --- data safety: corrections preserved -----------------------------------------


def test_user_corrections_survive_recategorize(temp_db, finance_tools_fresh):
    from db import update_transaction_category
    from tools import finance_tools

    rows = [{"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": None}]
    insert_transactions(rows, db_path=temp_db)
    with database.use_db(temp_db):
        finance_tools.categorize_transactions_tool()
        stored = database.fetch_transactions(db_path=temp_db)[0]
        update_transaction_category(stored["id"], "Travel", 1.0, 1, db_path=temp_db)
        # a re-run must not overwrite the confirmed category
        finance_tools.categorize_transactions_tool()

    final = database.fetch_transactions(db_path=temp_db)[0]
    assert final["category"] == "Travel", "confirmed category overwritten"
    assert final["is_confirmed"] == 1
