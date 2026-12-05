"""Regression tests for offline chat behaviour.

Covers:
* greetings and off-topic messages are answered locally (no tool calls),
* explicit month+year parsing ('November 2025' is used verbatim),
* readable SQL answers (currency for money, plain counts, friendly
  no-results messages, no raw field names or None),
* existing finance questions keep working.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import db as database
from agent import rule_agent


NOVEMBER_2025_ROWS = [
    {"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": "Food"},
    {"date": "2025-11-08", "description": "Swiggy order", "amount": 450.0, "category": "Food"},
    {"date": "2025-11-12", "description": "Kacchi Bhai restaurant", "amount": 700.0, "category": "Food"},
    {"date": "2025-11-20", "description": "Uber ride", "amount": 150.0, "category": "Travel"},
    {"date": "2025-11-25", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
]


@pytest.fixture()
def november_db(temp_db):
    """Transactions in November 2025 - a different year than 'today'."""
    database.insert_transactions(NOVEMBER_2025_ROWS, db_path=temp_db)
    return temp_db


# --- intent detection -----------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("hello", "greeting"),
        ("Hey there!", "greeting"),
        ("thank you", "greeting"),
        ("Good morning", "greeting"),
        ("What is the capital of France?", "unsupported"),
        ("Tell me a joke", "unsupported"),
        ("What's the weather tomorrow?", "unsupported"),
        ("How much did I spend on Food in November 2025?", "sql"),
        ("Predict my spending for next month.", "forecast"),
        ("Set a monthly limit of 6000 for Food.", "budget"),
        ("Can I afford a 20000 Tk trip next month?", "afford"),
        ("Show me suspicious transactions.", "anomaly"),
    ],
)
def test_intent_detection(question, intent):
    assert rule_agent.detect_intent(question) == intent


# --- greetings and off-topic messages make no tool calls -------------------------


@pytest.mark.parametrize("message", ["hello", "Hey there!", "thank you"])
def test_greeting_replies_without_any_tool_call(agent, temp_db, message):
    with database.use_db(temp_db):
        state = agent.run(message)

    assert state["steps"] == [], "a greeting must not call any finance tool"
    assert state["observations"] == []
    assert "finance" in state["answer"].lower()
    assert "expense_total" not in state["answer"], "raw SQL output leaked into the answer"


def test_unrelated_question_asks_for_clarification_without_tools(agent, temp_db):
    with database.use_db(temp_db):
        state = agent.run("What is the capital of France?")

    assert state["steps"] == [], "an off-topic question must not call any finance tool"
    assert state["observations"] == []
    assert "personal-finance assistant" in state["answer"]
    assert "November 2025" in state["answer"], "clarification should show an example question"


def test_greeting_with_finance_content_still_runs_sql(agent, november_db):
    """Small talk in front of a real question must not block the question."""
    with database.use_db(november_db):
        state = agent.run("Hello, how much did I spend on Food in November 2025?")

    assert "run_sql_query" in [s["tool"] for s in state["steps"]]
    assert "1,450" in state["answer"]


# --- explicit month + year parsing ------------------------------------------------


def test_month_year_parser_uses_the_requested_year():
    assert rule_agent._mentioned_month("how much did i spend on food in november 2025?") == "2025-11"
    assert rule_agent._mentioned_month("spending on travel in nov of 2024") == "2024-11"
    assert rule_agent._mentioned_month("what did i buy in 2025-11?") == "2025-11"
    # no year -> relative behaviour is unchanged
    assert rule_agent._mentioned_month("why did i overspend in march?") == (
        f"{date.today().year if date.today().month >= 3 else date.today().year - 1}-03"
    )
    assert rule_agent._human_period("How much did I spend on Food in November 2025?") == "November 2025"


def test_build_sql_pins_the_requested_year():
    sql = rule_agent.build_sql("How much did I spend on Food in November 2025?")
    assert "strftime('%Y-%m', date) = '2025-11'" in sql, "requested year was replaced"


def test_food_spending_in_november_2025(agent, november_db):
    """The total must come from November 2025 even though 'now' is a later year."""
    with database.use_db(november_db):
        state = agent.run("How much did I spend on Food in November 2025?")

    assert "run_sql_query" in [s["tool"] for s in state["steps"]]
    assert "1,450" in state["answer"], f"wrong total: {state['answer']}"
    assert "November 2025" in state["answer"], "answer must state the requested period"
    assert "None" not in state["answer"]
    assert "expense_total" not in state["answer"]


# --- empty results and formatting -------------------------------------------------


def test_month_without_data_gets_clear_no_results_message(agent, temp_db):
    with database.use_db(temp_db):
        state = agent.run("How much did I spend on Food in November 2025?")

    assert "No matching transactions found for November 2025" in state["answer"]
    assert "None" not in state["answer"]
    assert "expense_total" not in state["answer"]


def test_counts_are_not_formatted_as_currency():
    observation = {
        "columns": ["description", "times", "expense_total"],
        "rows": [["Swiggy order", 6, 1570.0]],
        "row_count": 1,
    }
    (line,) = rule_agent._sql_lines(observation)
    assert "paid 6 times" in line
    assert "1,570" in line
    assert f"6{rule_agent.CURRENCY}" not in line  # count never gets a currency sign
    assert "times:" not in line and "expense_total" not in line  # no raw field names

    aggregate = {"columns": ["expense_total", "n"], "rows": [[1250.0, 3]], "row_count": 1}
    (line,) = rule_agent._sql_lines(aggregate)
    assert "Total spent" in line and "1,250" in line
    assert "3 transactions" in line
    assert f"3{rule_agent.CURRENCY}" not in line


def test_singular_counts_read_naturally():
    observation = {
        "columns": ["expense_total", "n"],
        "rows": [[900.0, 1]],
        "row_count": 1,
    }
    (line,) = rule_agent._sql_lines(observation)
    assert "1 transaction" in line and "1 transactions" not in line


def test_empty_aggregate_is_treated_as_no_results():
    observation = {"columns": ["expense_total", "n"], "rows": [[None, 0]], "row_count": 1}
    assert rule_agent._is_empty_result(observation) is True
    assert rule_agent._sql_lines(observation) == []


# --- existing finance questions keep working --------------------------------------


def test_most_expensive_category_still_works(agent, november_db):
    with database.use_db(november_db):
        state = agent.run("What is my most expensive category?")

    assert "run_sql_query" in [s["tool"] for s in state["steps"]]
    assert "Food" in state["answer"]
    assert "1,450" in state["answer"]  # 300 + 450 + 700, all in Food
    assert "expense_total" not in state["answer"]


def test_budget_request_still_creates_budget(agent, november_db):
    from db import fetch_budgets

    with database.use_db(november_db):
        state = agent.run("Set a monthly limit of 6000 for Food.")

    assert "create_budget" in [s["tool"] for s in state["steps"]]
    budgets = {b["category"]: b["monthly_limit"] for b in fetch_budgets(db_path=november_db)}
    assert budgets.get("Food") == 6000.0
    assert "6,000" in state["answer"]


def test_affordability_still_read_only(agent, november_db):
    from db import fetch_budgets

    with database.use_db(november_db):
        state = agent.run("Can I afford a 20000 Tk trip next month?", income=50000.0)

    assert "estimate_affordability" in [s["tool"] for s in state["steps"]]
    assert "create_budget" not in [s["tool"] for s in state["steps"]]
    assert fetch_budgets(db_path=november_db) == [], "affordability must not write budgets"


def test_last_month_question_still_works(agent, temp_db, seeded_transactions):
    """The relative 'last month' path is unchanged by the explicit-year support."""
    with database.use_db(temp_db):
        state = agent.run("How much did I spend on Food last month?")

    assert "run_sql_query" in [s["tool"] for s in state["steps"]]
    assert "last month" in state["answer"]
    assert "No matching transactions" not in state["answer"]  # fixture has last-month rows
