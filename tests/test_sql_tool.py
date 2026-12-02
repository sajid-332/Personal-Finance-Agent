"""Unit tests for the read-only SQL guard.

Run with:  ``pytest -q tests/test_sql_tool.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from db import init_db, insert_transactions
from tools.sql_tool import run_sql_query, validate_select


@pytest.fixture()
def temp_db(tmp_path):
    path = tmp_path / "test.db"
    init_db(path)
    insert_transactions(
        [
            {"date": "2025-01-05", "description": "Swiggy order", "amount": 320.0},
            {"date": "2025-01-07", "description": "Uber ride", "amount": 140.0},
            {"date": "2025-02-01", "description": "Swiggy order", "amount": 280.0},
        ],
        db_path=path,
    )
    return path


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO budgets VALUES ('Food', 100)",
        "UPDATE transactions SET amount = 0",
        "DELETE FROM transactions",
        "DROP TABLE transactions",
        "PRAGMA table_info(transactions)",
        "SELECT 1; DROP TABLE transactions",
        "SELECT * FROM transactions -- sneaky",
        "SELECT * /* hi */ FROM transactions",
        "SELECT * FROM secret_table",
        "ATTACH DATABASE 'x' AS y",
    ],
)
def test_validate_rejects_unsafe_queries(sql):
    with pytest.raises(ValueError):
        validate_select(sql)


def test_validate_allows_plain_select():
    cleaned = validate_select(
        "select category, sum(amount) from transactions group by category"
    )
    assert cleaned.lower().startswith("select")


def test_run_sql_query_returns_rows(temp_db):
    result = run_sql_query(
        "SELECT description, SUM(amount) AS total FROM transactions GROUP BY description",
        db_path=temp_db,
    )
    assert result["ok"] is True
    assert result["columns"] == ["description", "total"]
    assert len(result["rows"]) == 2  # Swiggy 600, Uber 140


def test_run_sql_query_appends_limit(temp_db):
    result = run_sql_query("SELECT * FROM transactions", db_path=temp_db)
    assert result["sql"].lower().endswith("limit 200")
