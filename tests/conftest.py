"""Shared test fixtures.

Every test runs against a temporary SQLite database and a temporary models
directory - the user's ``data/finance.db``, backups and saved models are
never touched. The redirection happens *before* any project module is
imported via environment variables (see below).
"""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Redirect DB + models BEFORE config/db are imported anywhere in the process.
_TMP_DIR = tempfile.mkdtemp(prefix="finance_agent_tests_")
os.environ.setdefault("FINANCE_AGENT_DB_PATH", str(Path(_TMP_DIR) / "session_finance.db"))
os.environ.setdefault("FINANCE_AGENT_MODELS_DIR", str(Path(_TMP_DIR) / "session_models"))
os.environ.pop("ANTHROPIC_API_KEY", None)  # tests must never call the LLM
os.environ.pop("FINANCE_AGENT_ENABLE_LLM", None)

import db as _db  # noqa: E402  (import after env redirect)

_db.init_db()  # the session-level DB gets a schema so stray reads never crash


@pytest.fixture()
def temp_db(tmp_path):
    """A fresh, initialized temporary database file."""
    import db

    path = tmp_path / "test_finance.db"
    db.init_db(path)
    return path


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Redirect *all* implicit DB + model paths to a temp dir for one test."""
    import db
    import ml.model_store

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "isolated.db")
    monkeypatch.setattr(ml.model_store, "MODELS_DIR", tmp_path / "models")
    token = db.set_active_db(tmp_path / "isolated.db")
    db.init_db(tmp_path / "isolated.db")
    yield tmp_path
    db.reset_active_db(token)


@pytest.fixture()
def finance_tools_fresh(monkeypatch):
    """Reset the cached categorizer model between tests."""
    from tools import finance_tools

    monkeypatch.setattr(finance_tools, "_cached_model", None)
    return finance_tools


def _month_shift(base: date, n: int) -> date:
    total = base.year * 12 + (base.month - 1) + n
    return date(total // 12, total % 12 + 1, 1)


@pytest.fixture()
def seeded_transactions(temp_db):
    """Six completed months of synthetic expense data (some signed inflow).

    Inserts directly through db.insert_transactions; categories are attached
    so forecasting/analytics work without a trained model. Returns the rows.
    """
    import db

    today = date.today()
    rows: list[dict] = []
    for offset in range(-5, 0):  # five completed months
        month_start = _month_shift(today.replace(day=1), offset)
        rows += [
            {"date": month_start.replace(day=3).isoformat(), "description": "Swiggy order", "amount": 250.0, "category": "Food"},
            {"date": month_start.replace(day=6).isoformat(), "description": "Uber ride", "amount": 130.0, "category": "Travel"},
            {"date": month_start.replace(day=9).isoformat(), "description": "Aldi supermarket", "amount": 1800.0, "category": "Groceries"},
            {"date": month_start.replace(day=12).isoformat(), "description": "Amazon order", "amount": 2400.0, "category": "Shopping"},
            {"date": month_start.replace(day=15).isoformat(), "description": "Electricity bill DPDC", "amount": 1100.0, "category": "Bills"},
            {"date": month_start.replace(day=18).isoformat(), "description": "House rent - Landlord transfer", "amount": 19000.0, "category": "Rent"},
            {"date": month_start.replace(day=20).isoformat(), "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
        ]
    # one planted duplicate pair (same merchant+amount, next day) for anomaly tests
    dup_day = _month_shift(today.replace(day=1), -1).replace(day=10)
    rows.append({"date": dup_day.isoformat(), "description": "Star Kebab dinner", "amount": 900.0, "category": "Food"})
    rows.append({"date": (dup_day + timedelta(days=1)).isoformat(), "description": "Star Kebab dinner", "amount": 900.0, "category": "Food"})
    # one extra Swiggy row -> "Swiggy order" is the unique most frequent merchant
    prev_start = _month_shift(today.replace(day=1), -1)
    rows.append({"date": prev_start.replace(day=25).isoformat(), "description": "Swiggy order", "amount": 320.0, "category": "Food"})

    db.insert_transactions(rows, db_path=temp_db)
    return rows


@pytest.fixture()
def agent():
    from agent.graph import PersonalFinanceAgent

    return PersonalFinanceAgent()
