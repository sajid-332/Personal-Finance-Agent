"""Central configuration for the Personal Finance Agent.

Every module reads paths, categories and thresholds from here so behaviour
can be tuned in one place.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = DATA_DIR / "finance.db"
RAW_CSV_PATH = DATA_DIR / "raw_transactions.csv"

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

# --- Agent rules ---------------------------------------------------------------
MAX_TOOL_CALLS = 5                 # hard cap per question
LOW_CONFIDENCE_THRESHOLD = 0.70    # below this the agent asks the user
MAX_SQL_ROWS = 200                 # safety cap for read-only queries

# --- ML parameters --------------------------------------------------------------
ANOMALY_CONTAMINATION = 0.03       # expected anomaly fraction for Isolation Forest
ZSCORE_THRESHOLD = 3.0             # |z| above this flags a transaction
DUPLICATE_WINDOW_HOURS = 24        # same merchant + amount inside this window = duplicate
FORECAST_VALIDATION_MONTHS = 3     # walk-forward hold-out size

# --- Display ---------------------------------------------------------------------
CURRENCY = "\u09f3"  # Bangladeshi Taka sign; change to "$", "\u20b9", ... as needed
