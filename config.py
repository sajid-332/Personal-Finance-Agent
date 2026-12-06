"""Central configuration for the Personal Finance Agent.

Every module reads paths, categories and thresholds from here so behaviour
can be tuned in one place.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

# The database location can be redirected with FINANCE_AGENT_DB_PATH (used by
# the test suite and headless runs so they never touch the user's data).
DB_PATH = Path(os.environ.get("FINANCE_AGENT_DB_PATH") or DATA_DIR / "finance.db")
RAW_CSV_PATH = DATA_DIR / "raw_transactions.csv"
DEMO_DATA_DIR = DATA_DIR / "demo_datasets"
# Same idea for saved models: tests redirect this so they never write into
# the user's models/ directory.
MODELS_DIR = Path(os.environ.get("FINANCE_AGENT_MODELS_DIR") or ROOT_DIR / "models")

# --- Amount sign convention ----------------------------------------------------
# amount > 0 : money out (an expense, the normal case)
# amount < 0 : money in (a salary credit or a refund of a purchase)
# Amounts are unsigned magnitudes for expenses - never store expenses negative.
INCOME_CATEGORY = "Income"  # special label for salary-like rows; not a budget category

# Explicit transaction types stored in the transactions table:
#   'expense' - money out (amount > 0)
#   'income'  - salary-like money in (amount < 0, category 'Income')
#   'refund'  - money in that reverses a purchase (amount < 0, expense category)
# Legacy rows without a type fall back to the category heuristic in analytics.
TRANSACTION_TYPES = ("expense", "income", "refund")

# Deterministic rules for classifying *unlabelled* money-in rows (the ML model
# is expense-only and never predicts Income). A money-in row matching none of
# these keywords is ambiguous and routed to the user for review instead of
# being silently guessed.
INCOME_KEYWORDS: tuple[str, ...] = (
    "salary", "payroll", "wage", "stipend", "pension", "payout",
    "drawings", "employer credit", "direct deposit", "monthly salary",
)
REFUND_KEYWORDS: tuple[str, ...] = (
    "refund", "reversal", "rebate", "cashback", "chargeback", "return credit",
)

# --- Expense categories -------------------------------------------------------
CATEGORIES: list[str] = [
    "Food",
    "Groceries",
    "Rent",
    "Travel",
    "Shopping",
    "Bills",
    "Health",
    "Entertainment",
    "Others",
]
OTHER_CATEGORY = "Others"

# Categories offered in correction / review dropdowns: every expense category
# plus Income, so a salary row can be confirmed manually. Income stays out of
# CATEGORIES itself and therefore out of budgets and expense-only charts.
REVIEW_CATEGORIES: list[str] = CATEGORIES + [INCOME_CATEGORY]

# --- Agent rules ---------------------------------------------------------------
MAX_TOOL_CALLS = 5                 # hard cap per question
LOW_CONFIDENCE_THRESHOLD = 0.70    # below this the agent asks the user
MAX_SQL_ROWS = 200                 # safety cap for read-only queries

# --- Privacy ---------------------------------------------------------------------
# External LLM (Claude) use is disabled unless BOTH are true:
#   1. ANTHROPIC_API_KEY is set in the environment, and
#   2. FINANCE_AGENT_ENABLE_LLM=1 is set (explicit opt-in).
# When enabled, the question text and tool observations (which can include
# transaction descriptions and amounts) are sent to the Anthropic API.
ENABLE_LLM_ENV = "FINANCE_AGENT_ENABLE_LLM"

# --- ML parameters --------------------------------------------------------------
ANOMALY_CONTAMINATION = 0.03       # expected anomaly fraction for Isolation Forest
ZSCORE_THRESHOLD = 3.0             # |z| above this flags a transaction
DUPLICATE_WINDOW_HOURS = 24        # same merchant + amount inside this window = duplicate
FORECAST_VALIDATION_MONTHS = 3     # walk-forward hold-out size

# --- Display ---------------------------------------------------------------------
CURRENCY = "\u09f3"  # Bangladeshi Taka sign; change to "$", "\u20b9", ... as needed
