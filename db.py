"""SQLite persistence layer for the Personal Finance Agent.

All state lives in ``data/finance.db`` across four tables: transactions,
corrections (user feedback), budgets and agent_logs. Every helper opens a
short-lived connection and accepts an optional ``db_path`` so tests can run
against a temporary database.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    date         TEXT    NOT NULL,
    description  TEXT    NOT NULL,
    amount       REAL    NOT NULL,
    category     TEXT,
    confidence   REAL,
    is_confirmed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS corrections (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    description      TEXT NOT NULL,
    correct_category TEXT NOT NULL,
    date             TEXT
);

CREATE TABLE IF NOT EXISTS budgets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    category      TEXT UNIQUE NOT NULL,
    monthly_limit REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_logs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    question   TEXT NOT NULL,
    tools_used TEXT,
    answer     TEXT,
    timestamp  TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a connection with dict-style row access."""
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def open_db(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and always closes."""
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Create all tables if they do not exist yet."""
    with open_db(db_path) as conn:
        conn.executescript(SCHEMA)


# --- transactions -------------------------------------------------------------


def insert_transactions(rows: Sequence[dict], db_path: Path | str | None = None) -> int:
    """Insert raw transactions (category is filled later by the classifier)."""
    payload = [
        (str(r["date"]), str(r["description"]), float(r["amount"]))
        for r in rows
    ]
    with open_db(db_path) as conn:
        conn.executemany(
            "INSERT INTO transactions (date, description, amount) VALUES (?, ?, ?)",
            payload,
        )
    return len(payload)


def fetch_transactions(
    date_from: str | None = None,
    date_to: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Return transactions ordered by date (newest first), optionally filtered."""
    sql = (
        "SELECT id, date, description, amount, category, confidence, is_confirmed "
        "FROM transactions"
    )
    clauses: list[str] = []
    params: list[str] = []
    if date_from:
        clauses.append("date >= ?")
        params.append(str(date_from))
    if date_to:
        clauses.append("date <= ?")
        params.append(str(date_to))
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY date DESC, id DESC"
    with open_db(db_path) as conn:
        return [dict(row) for row in conn.execute(sql, params)]


def fetch_uncategorized(db_path: Path | str | None = None) -> list[dict]:
    """Rows still waiting for a category prediction."""
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT id, date, description, amount FROM transactions "
            "WHERE category IS NULL ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def update_transaction_category(
    txn_id: int,
    category: str,
    confidence: float,
    is_confirmed: int,
    db_path: Path | str | None = None,
) -> None:
    """Store a predicted (or user-confirmed) category for one transaction."""
    with open_db(db_path) as conn:
        conn.execute(
            "UPDATE transactions SET category = ?, confidence = ?, is_confirmed = ? "
            "WHERE id = ?",
            (category, float(confidence), int(is_confirmed), int(txn_id)),
        )


def fetch_date_bounds(db_path: Path | str | None = None) -> tuple[str | None, str | None]:
    """(min_date, max_date) across all transactions, or (None, None) when empty."""
    with open_db(db_path) as conn:
        row = conn.execute("SELECT MIN(date), MAX(date) FROM transactions").fetchone()
    return (row[0], row[1]) if row else (None, None)


def count_transactions(db_path: Path | str | None = None) -> int:
    with open_db(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])


# --- corrections --------------------------------------------------------------


def save_correction(
    description: str,
    correct_category: str,
    date: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Persist a user correction so the categorizer can learn from it."""
    with open_db(db_path) as conn:
        conn.execute(
            "INSERT INTO corrections (description, correct_category, date) VALUES (?, ?, ?)",
            (str(description), str(correct_category), date),
        )


def fetch_corrections(db_path: Path | str | None = None) -> list[dict]:
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT id, description, correct_category, date FROM corrections ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


# --- budgets ------------------------------------------------------------------


def upsert_budget(category: str, monthly_limit: float, db_path: Path | str | None = None) -> None:
    with open_db(db_path) as conn:
        conn.execute(
            "INSERT INTO budgets (category, monthly_limit) VALUES (?, ?) "
            "ON CONFLICT(category) DO UPDATE SET monthly_limit = excluded.monthly_limit",
            (str(category), float(monthly_limit)),
        )


def fetch_budgets(db_path: Path | str | None = None) -> list[dict]:
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT id, category, monthly_limit FROM budgets ORDER BY category"
        ).fetchall()
    return [dict(row) for row in rows]


# --- agent logs ---------------------------------------------------------------


def add_agent_log(
    question: str,
    tools_used: str,
    answer: str,
    db_path: Path | str | None = None,
) -> None:
    """Record one agent interaction for later evaluation."""
    with open_db(db_path) as conn:
        conn.execute(
            "INSERT INTO agent_logs (question, tools_used, answer) VALUES (?, ?, ?)",
            (question, tools_used, answer),
        )


def fetch_agent_logs(limit: int = 50, db_path: Path | str | None = None) -> list[dict]:
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT id, question, tools_used, answer, timestamp FROM agent_logs "
            "ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]
