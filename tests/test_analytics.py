"""Fix 5 - income, expenses and refunds (sign conventions, period labels)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import analytics
from agent import rule_agent
from tools.sql_tool import run_sql_query, validate_select


def _frame():
    return pd.DataFrame(
        [
            {"date": "2025-01-05", "description": "Swiggy order", "amount": 250.0, "category": "Food"},
            {"date": "2025-01-08", "description": "Aldi supermarket", "amount": 1000.0, "category": "Groceries"},
            {"date": "2025-01-31", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
            {"date": "2025-02-03", "description": "Swiggy order", "amount": 300.0, "category": "Food"},
            {"date": "2025-02-14", "description": "Refund - Aldi supermarket", "amount": -200.0, "category": "Groceries"},
            {"date": "2025-03-01", "description": "Netflix subscription", "amount": 500.0, "category": "Entertainment"},
        ]
    )


def test_total_spent_ignores_money_in():
    df = _frame()
    assert analytics.total_spent(df) == 250.0 + 1000.0 + 300.0 + 500.0


def test_total_inflow_and_refunds():
    df = _frame()
    assert analytics.total_inflow(df) == 48200.0
    # refund references a merchant seen in spending
    assert analytics.refund_total(df) == 200.0


def test_period_labels_and_monthly_average():
    df = _frame()
    assert analytics.months_in_period(df) == 3
    assert analytics.period_label(df) == "2025-01-05 to 2025-03-01"
    # (250+1000+300+500) / 3 months
    assert analytics.monthly_average_spent(df) == (250.0 + 1000.0 + 300.0 + 500.0) / 3


def test_monthly_series_split_by_sign():
    df = _frame()
    spend = analytics.monthly_spend_series(df)
    inflow = analytics.monthly_inflow_series(df)
    assert spend["2025-01"] == 1250.0
    assert spend["2025-02"] == 300.0
    assert inflow["2025-01"] == 48000.0
    assert inflow["2025-02"] == 200.0  # refund shows up as money in


def test_sql_totals_only_sum_expenses(temp_db):
    from db import insert_transactions

    insert_transactions(_frame().to_dict("records"), db_path=temp_db)
    sql = validate_select(
        "SELECT category, SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END) "
        "AS expense_total FROM transactions GROUP BY category"
    )
    result = run_sql_query(sql, db_path=temp_db)
    totals = {row[0]: row[1] for row in result["rows"]}
    assert totals["Groceries"] == 1000.0, "money-in rows leaked into expense totals"
    assert "Income" not in totals or totals.get("Income", 0) == 0


def test_build_sql_expense_totals_use_case_expression():
    sql = rule_agent.build_sql("What was my total spending?")
    assert "CASE WHEN amount > 0" in sql, "spend SQL must exclude money-in rows"
    sql_cat = rule_agent.build_sql("How much did I spend on Food?")
    assert "CASE WHEN amount > 0" in sql_cat


def test_forecaster_ignores_money_in():
    from ml import forecaster

    df = _frame()
    series = forecaster.monthly_series(df, None)
    # money-in rows (negative amounts) never enter the forecast series
    assert (series >= 0).all()
    assert series.sum() == 1250.0 + 300.0 + 500.0
