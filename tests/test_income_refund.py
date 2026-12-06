"""Income / refund / category-labeling regression tests.

Covers the reported bugs:
* salary rows (negative, unlabelled) were sent through the expense-only
  model and labelled Food,
* every money-in row counted as a refund on the dashboard,
* Income missing from the low-confidence correction dropdown,
* the demo CSV's correct labels being discarded on import.

Sign convention: amount > 0 = expense, amount < 0 = money in.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import analytics
import db as database
from config import CATEGORIES, INCOME_CATEGORY, REVIEW_CATEGORIES
from db import fetch_transactions, insert_transactions
from tools.importer import import_rows


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


SALARY = {"date": "2025-11-05", "description": "Monthly salary credit - Rahman Textile Mills", "amount": -99320.0, "category": None}
CAFE_REFUND = {"date": "2025-11-06", "description": "Refund - City cafe latte", "amount": -850.0, "category": None}
CAFE_PURCHASE = {"date": "2025-11-07", "description": "City cafe latte", "amount": 850.0, "category": None}
GROCERIES = {"date": "2025-11-08", "description": "Aldi supermarket", "amount": 1200.0, "category": None}


# --- 1. salary is Income, counted as income, never a refund -------------------------


def test_salary_is_income_not_refund(temp_db, finance_tools_fresh):
    """A -99,320 salary row gets Income automatically and counts as income."""
    from tools import finance_tools

    insert_transactions([SALARY], db_path=temp_db)
    with database.use_db(temp_db):
        result = finance_tools.categorize_transactions_tool()

    rows = fetch_transactions(db_path=temp_db)
    assert rows[0]["category"] == INCOME_CATEGORY, "salary not labelled Income"
    assert rows[0]["transaction_type"] == "income"
    frame = _frame(rows)
    assert analytics.income_total(frame) == 99320.0
    assert analytics.refund_total(frame) == 0.0, "salary counted as a refund"
    assert analytics.total_spent(frame) == 0.0


# --- 2 & 3. cafe refund vs cafe purchase ---------------------------------------------


def test_cafe_refund_is_refund_not_expense(temp_db, finance_tools_fresh):
    from tools import finance_tools

    insert_transactions([CAFE_REFUND], db_path=temp_db)
    with database.use_db(temp_db):
        finance_tools.categorize_transactions_tool()

    frame = _frame(fetch_transactions(db_path=temp_db))
    assert analytics.total_spent(frame) == 0.0, "refund counted as an expense"
    assert analytics.refund_total(frame) == 850.0
    assert analytics.income_total(frame) == 0.0


def test_positive_cafe_purchase_is_expense(temp_db, finance_tools_fresh):
    from tools import finance_tools

    insert_transactions([CAFE_PURCHASE], db_path=temp_db)
    with database.use_db(temp_db):
        finance_tools.categorize_transactions_tool()

    frame = _frame(fetch_transactions(db_path=temp_db))
    assert analytics.total_spent(frame) == 850.0
    assert analytics.refund_total(frame) == 0.0
    assert analytics.income_total(frame) == 0.0


# --- 4. dashboard totals: income, refunds, spending, net ------------------------------


def test_dashboard_totals_income_refunds_spending_net(temp_db, finance_tools_fresh):
    from tools import finance_tools

    insert_transactions([SALARY, CAFE_REFUND, CAFE_PURCHASE, GROCERIES], db_path=temp_db)
    with database.use_db(temp_db):
        finance_tools.categorize_transactions_tool()

    frame = _frame(fetch_transactions(db_path=temp_db))
    assert analytics.income_total(frame) == 99320.0
    assert analytics.refund_total(frame) == 850.0
    assert analytics.total_spent(frame) == 850.0 + 1200.0
    assert analytics.total_inflow(frame) == 99320.0 + 850.0
    net = analytics.income_total(frame) + analytics.refund_total(frame) - analytics.total_spent(frame)
    assert net == pytest.approx(98120.0)
    # salary must not appear anywhere as a refund
    salary_row = frame[frame["description"] == SALARY["description"]].iloc[0]
    assert salary_row["category"] == INCOME_CATEGORY


# --- 5. demo CSV labels survive import -----------------------------------------------


def test_demo_csv_labels_survive_import(temp_db, finance_tools_fresh):
    """Importing a labelled CSV must keep the labels - only NULL rows are auto-categorized."""
    csv_path = Path(__file__).resolve().parents[1] / "data" / "demo_datasets" / "young_professional.csv"
    demo = pd.read_csv(csv_path)
    import_rows(demo.to_dict("records"), filename="young_professional.csv", db_path=temp_db)
    with database.use_db(temp_db):
        from tools import finance_tools

        finance_tools.categorize_transactions_tool()

    stored = pd.DataFrame(fetch_transactions(db_path=temp_db))
    assert len(stored) == len(demo), "labelled demo rows lost on import"
    merged = demo.merge(stored, on=["date", "description", "amount"], suffixes=("_csv", "_db"))
    assert len(merged) == len(demo)
    assert (merged["category_csv"] == merged["category_db"]).all(), "demo labels were overwritten"
    # salary rows keep the Income label from the CSV and are typed income;
    # refund rows (negative Shopping rows) are typed refund, never income
    negative = stored[stored["amount"] < 0]
    assert (negative["category"] == INCOME_CATEGORY).any()
    salary = negative[negative["category"] == INCOME_CATEGORY]
    assert (salary["transaction_type"] == "income").all()
    refunds = negative[negative["category"] != INCOME_CATEGORY]
    assert (refunds["transaction_type"] == "refund").all()


def test_importer_preserves_category_labels(temp_db):
    """The importer passes supplied labels through and never overwrites them."""
    rows = [
        {"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": "Food"},
        {"date": "2025-11-05", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
    ]
    import_rows(rows, filename="labels.csv", db_path=temp_db)
    stored = fetch_transactions(db_path=temp_db)
    categories = {r["description"]: r["category"] for r in stored}
    assert categories["Swiggy order"] == "Food"
    assert categories["Monthly salary credit"] == INCOME_CATEGORY


# --- 6. Income selectable in manual review, not a budget category ---------------------


def test_income_selectable_in_review_not_budget_category():
    """Income is in REVIEW_CATEGORIES (dropdown options) but not CATEGORIES (budgets)."""
    assert INCOME_CATEGORY in REVIEW_CATEGORIES
    assert INCOME_CATEGORY not in CATEGORIES
    assert set(CATEGORIES) <= set(REVIEW_CATEGORIES)


def test_income_budget_rejected(finance_tools_fresh):
    from tools import finance_tools

    result = finance_tools.create_budget_tool(INCOME_CATEGORY, 5000.0)
    assert result["ok"] is False, "Income must never become a budget category"
    from db import fetch_budgets

    assert fetch_budgets() == []


# --- 7. confirmed categories are never overwritten ------------------------------------


def test_confirmed_categories_not_overwritten(temp_db, finance_tools_fresh):
    from tools import finance_tools

    rows = [
        {"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": "Food"},
        {"date": "2025-11-06", "description": "Netflix subscription", "amount": 500.0, "category": "None"},
    ]
    rows[1]["category"] = None
    insert_transactions(rows, db_path=temp_db)
    from db import update_transaction_category

    update_transaction_category(1, "Food", 1.0, 1, db_path=temp_db)  # mark confirmed
    with database.use_db(temp_db):
        finance_tools.categorize_transactions_tool()

    stored = {r["description"]: r["category"] for r in fetch_transactions(db_path=temp_db)}
    assert stored["Swiggy order"] == "Food", "confirmed Food overwritten"
    assert stored["Netflix subscription"] is not None


def test_categorize_only_fills_null_categories(temp_db, finance_tools_fresh):
    """A labelled row keeps its label even when the model is consulted."""
    from tools import finance_tools

    rows = [
        {"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": "Travel"},
        {"date": "2025-11-06", "description": "Amazon order", "amount": 1500.0, "category": None},
    ]
    insert_transactions(rows, db_path=temp_db)
    with database.use_db(temp_db):
        finance_tools.categorize_transactions_tool()
    stored = {r["description"]: r["category"] for r in fetch_transactions(db_path=temp_db)}
    assert stored["Swiggy order"] == "Travel", "supplied label was overwritten"
    assert stored["Amazon order"] is not None, "unlabelled row not categorized"


# --- ambiguous money-in routed to review -----------------------------------------------


def test_ambiguous_inflow_routed_for_review(temp_db, finance_tools_fresh):
    """Money-in that is neither salary-like nor refund-like is NOT guessed."""
    from tools import finance_tools

    ambiguous = {"date": "2025-11-05", "description": "Transfer from Sabrina", "amount": -5000.0, "category": None}
    insert_transactions([ambiguous], db_path=temp_db)
    with database.use_db(temp_db):
        result = finance_tools.categorize_transactions_tool()

    rows = fetch_transactions(db_path=temp_db)
    assert rows[0]["category"] is None, "ambiguous inflow was guessed"
    assert rows[0]["transaction_type"] is None
    assert len(result["review_inflows"]) == 1
    assert result["review_inflows"][0]["description"] == "Transfer from Sabrina"


def test_user_confirmation_of_inflow_sets_type(temp_db):
    """A manual 'Income' confirmation persists the income type, not a refund."""
    from db import update_transaction_category

    insert_transactions(
        [{"date": "2025-11-05", "description": "Transfer from Sabrina", "amount": -5000.0, "category": None}],
        db_path=temp_db,
    )
    update_transaction_category(1, INCOME_CATEGORY, 1.0, 1, db_path=temp_db)
    row = fetch_transactions(db_path=temp_db)[0]
    assert row["category"] == INCOME_CATEGORY
    assert row["transaction_type"] == "income", "confirmed Income still typed as refund"


def test_legacy_rows_without_type_fallback_to_category():
    """Frames from older releases (no transaction_type column) still split correctly."""
    frame = pd.DataFrame(
        [
            {"date": "2025-01-31", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
            {"date": "2025-02-14", "description": "Refund - Aldi supermarket", "amount": -200.0, "category": "Groceries"},
            {"date": "2025-02-03", "description": "Aldi supermarket", "amount": 1000.0, "category": "Groceries"},
        ]
    )
    assert analytics.income_total(frame) == 48000.0
    assert analytics.refund_total(frame) == 200.0
    assert analytics.total_spent(frame) == 1000.0


def test_monthly_series_income_refund_split():
    frame = pd.DataFrame(
        [
            {"date": "2025-01-31", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income", "transaction_type": "income"},
            {"date": "2025-01-14", "description": "Refund - Aldi supermarket", "amount": -200.0, "category": "Groceries", "transaction_type": "refund"},
            {"date": "2025-01-03", "description": "Aldi supermarket", "amount": 1000.0, "category": "Groceries", "transaction_type": "expense"},
        ]
    )
    income = analytics.monthly_income_series(frame)
    refunds = analytics.monthly_refund_series(frame)
    assert income["2025-01"] == 48000.0
    assert refunds["2025-01"] == 200.0


# --- db migration: existing data preserved --------------------------------------------


def test_migration_preserves_existing_rows(tmp_path):
    """init_db on an old-schema database adds transaction_type without touching rows."""
    import sqlite3

    old_db = tmp_path / "old_release.db"
    old_schema = """
    CREATE TABLE transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        description TEXT NOT NULL,
        amount REAL NOT NULL,
        category TEXT,
        confidence REAL,
        is_confirmed INTEGER NOT NULL DEFAULT 0,
        import_batch_id INTEGER
    );
    """
    with sqlite3.connect(old_db) as conn:
        conn.executescript(old_schema)
        conn.execute(
            "INSERT INTO transactions (date, description, amount, category, is_confirmed) "
            "VALUES ('2025-01-01', 'Swiggy order', 250.0, 'Food', 1)"
        )

    database.init_db(old_db)  # additive migration
    rows = database.fetch_transactions(db_path=old_db)
    assert len(rows) == 1, "migration lost user data"
    assert rows[0]["category"] == "Food"
    assert rows[0]["is_confirmed"] == 1
    assert rows[0]["transaction_type"] is None  # legacy row, classified lazily


def test_reimport_idempotent_with_labels(temp_db):
    """Re-importing a labelled statement must not duplicate rows."""
    rows = [
        {"date": "2025-11-05", "description": "Swiggy order", "amount": 300.0, "category": "Food"},
        {"date": "2025-11-05", "description": "Monthly salary credit", "amount": -48000.0, "category": "Income"},
    ]
    first = import_rows(rows, filename="s.csv", db_path=temp_db)
    second = import_rows(rows, filename="s.csv", db_path=temp_db)
    assert first["inserted"] == 2
    assert second["already_imported"] is True
    assert len(fetch_transactions(db_path=temp_db)) == 2
