"""Fix 4 - safe agent tests, schema initialization and answer correctness.

* the agent initializes its schema (fresh DB has no agent_logs problem),
* every agent interaction lands in the *temporary* test database,
* answers are checked for expected values, not only tool selection,
* side effects (budget rows) are checked after the full question suite.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import db as database
from db import count_transactions, fetch_agent_logs, fetch_budgets
from tests.test_questions import QUESTIONS, evaluate_agent


def _prev_month(today: date) -> date:
    first = today.replace(day=1)
    return first - timedelta(days=1)


@pytest.mark.usefixtures("seeded_transactions")
def test_agent_runs_on_fresh_database(tmp_path):
    """A brand-new empty DB file must not crash the agent (agent_logs bug)."""
    fresh = tmp_path / "brand_new.db"
    assert not fresh.exists()

    from agent.graph import PersonalFinanceAgent

    agent = PersonalFinanceAgent()
    with database.use_db(fresh):
        state = agent.run("Show me suspicious transactions.")

    assert "detect_anomalies" in [s["tool"] for s in state["steps"]]
    assert fresh.exists(), "fresh DB was not created"
    logs = fetch_agent_logs(db_path=fresh)
    assert len(logs) == 1, "interaction was not logged to the temp database"


def test_agent_logs_land_in_temp_db_only(agent, temp_db, seeded_transactions, isolated_env):
    with database.use_db(temp_db):
        agent.run("Predict my spending for next month.")
    logs = fetch_agent_logs(db_path=temp_db)
    assert len(logs) == 1
    assert "forecast_spending" in logs[0]["tools_used"]
    # the session-level env DB must not have been used
    session_db = Path(database.DB_PATH)
    if session_db.exists():
        assert len(fetch_agent_logs(db_path=session_db)) == 0


def test_expected_answer_values(agent, temp_db, seeded_transactions, isolated_env):
    """Answer correctness on fixture data with known numbers."""
    prev = _prev_month(date.today())

    # recompute the expected values straight from the fixture rows
    rows = pd.DataFrame(seeded_transactions)
    rows["month"] = rows["date"].str[:7]
    prev_key = f"{prev.year:04d}-{prev.month:02d}"
    food_prev = rows[(rows["month"] == prev_key) & (rows["category"] == "Food") & (rows["amount"] > 0)]["amount"].sum()

    with database.use_db(temp_db):
        state = agent.run("How much did I spend on Food last month?", income=50000.0)

    expected = f"{food_prev:,.0f}"
    assert expected in state["answer"], (
        f"answer does not contain the expected Food total {expected}: {state['answer']}"
    )


def test_most_expensive_answer(agent, temp_db, seeded_transactions, isolated_env):
    rows = pd.DataFrame(seeded_transactions)
    expenses = rows[rows["amount"] > 0]
    top = expenses.groupby("category")["amount"].sum().idxmax()

    with database.use_db(temp_db):
        state = agent.run("What is my most expensive category?")

    assert top in state["answer"], f"top category '{top}' missing from answer"


def test_merchant_frequency_answer(agent, temp_db, seeded_transactions, isolated_env):
    rows = pd.DataFrame(seeded_transactions)
    top_merchant = rows[rows["amount"] > 0].groupby("description")["description"].count().idxmax()

    with database.use_db(temp_db):
        state = agent.run("Which merchant do I pay most often?")

    assert top_merchant in state["answer"], f"merchant '{top_merchant}' missing from answer"


def test_categorize_answer_and_side_effect(agent, temp_db, isolated_env, finance_tools_fresh):
    database.insert_transactions(
        [
            {"date": "2025-05-01", "description": "Swiggy order", "amount": 300.0},
            {"date": "2025-05-02", "description": "Uber ride", "amount": 120.0},
        ],
        db_path=temp_db,
    )
    assert count_transactions(db_path=temp_db) == 2

    with database.use_db(temp_db):
        state = agent.run("Categorize my new transactions.")

    assert "Categorized 2" in state["answer"]
    rows = database.fetch_transactions(db_path=temp_db)
    assert all(r["category"] for r in rows), "categorize tool left rows uncategorized"


def test_full_suite_side_effects_only_explicit_budgets(agent, temp_db, isolated_env, finance_tools_fresh):
    """After all 20 questions only the two explicit budget requests exist."""
    with database.use_db(temp_db):
        report = evaluate_agent(agent, income=50000.0, verbose=False)

    assert report["score"] == 1.0, f"tool selection below 100%: {report['score']:.0%}"
    budgets = fetch_budgets(db_path=temp_db)
    assert {b["category"]: b["monthly_limit"] for b in budgets} == {
        "Food": 6000.0,
        "Shopping": 8000.0,
    }, f"unexpected budget side effects: {budgets}"


def test_questions_list_is_complete():
    """Sanity: 20 questions, each with expected tools declared."""
    assert len(QUESTIONS) == 20
    assert all(q.get("expected_tools") for q in QUESTIONS)
