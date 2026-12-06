"""SQLite persistence layer for the Personal Finance Agent.

State lives in ``data/finance.db`` (override the location with the
``FINANCE_AGENT_DB_PATH`` environment variable) across six tables:
transactions, import_batches, corrections, budgets, agent_logs.

Every helper opens a short-lived connection and accepts an optional
``db_path`` so tests can run against a temporary database. Tools and the
agent normally omit ``db_path``; tests then redirect *all* of them at once
with :func:`use_db`, so a test run can never touch the user's database.

Amount sign convention: ``amount > 0`` is money out (expense), ``amount < 0``
is money in (salary credit or refund).
"""
from __future__ import annotations

import contextvars
import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from config import DB_PATH, INCOME_CATEGORY, INCOME_KEYWORDS, REFUND_KEYWORDS

# Sign convention for the classification helpers:
#   amount > 0  -> 'expense', amount < 0 with income keywords -> 'income',
#   amount < 0 with refund keywords -> 'refund', other money-in -> None
#   (ambiguous - routed to the user for review instead of being guessed).

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date            TEXT    NOT NULL,
    description     TEXT    NOT NULL,
    amount          REAL    NOT NULL,
    category        TEXT,
    confidence      REAL,
    is_confirmed    INTEGER NOT NULL DEFAULT 0,
    import_batch_id INTEGER,
    transaction_type TEXT CHECK (transaction_type IN ('expense', 'income', 'refund') OR transaction_type IS NULL)
);

CREATE TABLE IF NOT EXISTS import_batches (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint   TEXT    NOT NULL UNIQUE,
    filename      TEXT,
    row_count     INTEGER NOT NULL,
    rows_inserted INTEGER NOT NULL,
    rows_skipped  INTEGER NOT NULL,
    imported_at   TEXT    DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS corrections (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    description      TEXT NOT NULL,
    correct_category TEXT NOT NULL,
    date             TEXT,
    transaction_id   INTEGER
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

# Columns added after the first release; older databases get them via a
# purely additive ALTER TABLE (no row is ever modified or removed).
_ADDED_COLUMNS = {
    "transactions": {
        "import_batch_id": "INTEGER",
        "transaction_type": "TEXT",
    },
    "corrections": {"transaction_id": "INTEGER"},
}

# --- active-database override (tests / headless runs) ----------------------------

_ACTIVE_DB: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "finance_active_db", default=None
)


def set_active_db(path: Path | str | None):
    """Redirect every ``db_path=None`` call to ``path``. Returns a reset token."""
    return _ACTIVE_DB.set(Path(path) if path else None)


def reset_active_db(token) -> None:
    _ACTIVE_DB.reset(token)


@contextmanager
def use_db(path: Path | str) -> Iterator[Path]:
    """Context manager: all implicit DB access inside the block hits ``path``."""
    token = set_active_db(path)
    try:
        yield Path(path)
    finally:
        reset_active_db(token)


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a connection with dict-style row access."""
    resolved = Path(db_path) if db_path else (_ACTIVE_DB.get() or DB_PATH)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved))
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
    """Create all tables if they do not exist yet and add missing columns.

    Schema changes are additive only (new tables / new nullable columns);
    no existing row is ever rewritten, so re-running on an existing database
    is safe.
    """
    with open_db(db_path) as conn:
        conn.executescript(SCHEMA)
        _add_missing_columns(conn)


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Column names of a table (works on databases created by any release)."""
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """ALTER TABLE for columns added after the first release (idempotent)."""
    for table, columns in _ADDED_COLUMNS.items():
        existing = _table_columns(conn, table)
        if not existing:
            continue
        for column, decl in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


# --- transactions -------------------------------------------------------------


def insert_transactions(
    rows: Sequence[dict],
    db_path: Path | str | None = None,
    import_batch_id: int | None = None,
) -> int:
    """Insert raw transactions (category is filled later by the classifier).

    Rows may carry an explicit ``category`` (labelled CSVs, fixtures); when
    absent the category is stored as NULL for the classifier. Money-in rows
    with an income/refund keyword in their description also get an explicit
    ``transaction_type`` ('income' or 'refund') so salary can be told apart
    from refunds without relying on the category label alone. Prefer
    :func:`tools.importer.import_rows` for anything a user uploads - it is
    idempotent, while this helper always appends.
    """
    with_category = any("category" in r and r["category"] is not None for r in rows)
    with open_db(db_path) as conn:
        has_batch_column = "import_batch_id" in _table_columns(conn, "transactions")
        has_type_column = "transaction_type" in _table_columns(conn, "transactions")
        payload = []
        for r in rows:
            base = [str(r["date"]), str(r["description"]), float(r["amount"])]
            if with_category:
                base.append(r.get("category"))
            if has_type_column:
                base.append(_classify_inflow(r, "transaction_type" in r))
            if import_batch_id is not None and has_batch_column:
                base.append(int(import_batch_id))
            payload.append(tuple(base))
        if not payload:
            return 0
        columns = "date, description, amount" + (", category" if with_category else "")
        if has_type_column:
            columns += ", transaction_type"
        if import_batch_id is not None and has_batch_column:
            columns += ", import_batch_id"
        placeholders = ", ".join("?" for _ in payload[0])
        conn.executemany(
            f"INSERT INTO transactions ({columns}) VALUES ({placeholders})", payload
        )
    return len(payload)


def _keyword_type(description: str) -> str | None:
    """Explicit type from the description alone (income vs refund keywords)."""
    text = str(description).lower()
    if any(word in text for word in INCOME_KEYWORDS):
        return "income"
    if any(word in text for word in REFUND_KEYWORDS):
        return "refund"
    return None


def _classify_inflow(row: dict, has_explicit: bool = False) -> str | None:
    """Transaction type for one row, or None when it is ambiguous money-in.

    Positive amounts are expenses. Negative amounts keep an explicit
    ``transaction_type`` if the row supplies one; otherwise income/refund
    keywords decide, and money-in matching neither stays NULL so the UI can
    route it to the user instead of silently guessing.
    """
    try:
        amount = float(row["amount"])
    except (TypeError, ValueError, KeyError):
        return None
    if amount > 0:
        return "expense"
    if has_explicit and row.get("transaction_type") in ("income", "refund"):
        return str(row["transaction_type"])
    keyword_type = _keyword_type(row.get("description", ""))
    if keyword_type:
        return keyword_type
    # a labelled Income category is still income without keywords
    if str(row.get("category") or "").strip().lower() == INCOME_CATEGORY.lower():
        return "income"
    return None


def classify_transaction_type(row: dict) -> str | None:
    """Public wrapper used by import/categorization flows."""
    return _classify_inflow(row, "transaction_type" in row)


def fetch_transactions(
    date_from: str | None = None,
    date_to: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Return transactions ordered by date (newest first), optionally filtered."""
    with open_db(db_path) as conn:
        has_type = "transaction_type" in _table_columns(conn, "transactions")
        type_expr = "transaction_type" if has_type else "NULL AS transaction_type"
        sql = (
            "SELECT id, date, description, amount, category, confidence, "
            f"is_confirmed, {type_expr} FROM transactions"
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
        return [dict(row) for row in conn.execute(sql, params)]


def fetch_uncategorized(db_path: Path | str | None = None) -> list[dict]:
    """Rows still waiting for a category prediction.

    Rows the user has manually confirmed (``is_confirmed = 1``) are never
    returned, so a re-categorization run cannot overwrite them.
    """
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
    """Store a predicted (or user-confirmed) category for one transaction.

    The transaction type is kept consistent with the new category: a
    confirmed ``Income`` row becomes ``transaction_type='income'`` so it is
    never counted as a refund, and a money-in row re-categorised into an
    expense category becomes a refund of that category's spending.
    """
    with open_db(db_path) as conn:
        has_type = "transaction_type" in _table_columns(conn, "transactions")
        if has_type:
            new_type = (
                "income"
                if str(category).strip().lower() == INCOME_CATEGORY.lower()
                else "refund"
            )
            conn.execute(
                "UPDATE transactions SET category = ?, confidence = ?, "
                "is_confirmed = ?, transaction_type = "
                "CASE WHEN amount < 0 THEN ? ELSE 'expense' END WHERE id = ?",
                (category, float(confidence), int(is_confirmed), new_type, int(txn_id)),
            )
        else:
            conn.execute(
                "UPDATE transactions SET category = ?, confidence = ?, "
                "is_confirmed = ? WHERE id = ?",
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


def transaction_key_counts(
    keys: Sequence[tuple[str, str, float]], db_path: Path | str | None = None
) -> dict[tuple[str, str, float], int]:
    """How many stored transactions match each (date, description, amount) key."""
    counts: dict[tuple[str, str, float], int] = {k: 0 for k in keys}
    if not keys:
        return counts
    with open_db(db_path) as conn:
        for date, description, amount in set(keys):
            row = conn.execute(
                "SELECT COUNT(*) FROM transactions "
                "WHERE date = ? AND description = ? AND ROUND(amount, 2) = ?",
                (date, description, round(float(amount), 2)),
            ).fetchone()
            counts[(date, description, round(float(amount), 2))] = int(row[0])
    return counts


# --- import batches ------------------------------------------------------------


def compute_fingerprint(rows: Sequence[dict]) -> str:
    """Stable SHA-256 over the normalized (date, description, amount) rows.

    Row order is preserved: the same file always yields the same
    fingerprint, so re-uploading it is detected even if the filename differs.
    """
    canon = "\n".join(
        f"{str(r['date']).strip()}|{str(r['description']).strip()}|{round(float(r['amount']), 2):.2f}"
        for r in rows
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def fingerprint_seen(fingerprint: str, db_path: Path | str | None = None) -> bool:
    with open_db(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM import_batches WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
    return row is not None


def record_import_batch(
    fingerprint: str,
    filename: str | None,
    row_count: int,
    rows_inserted: int,
    rows_skipped: int,
    db_path: Path | str | None = None,
) -> int:
    """Store one completed import; returns its batch id."""
    with open_db(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO import_batches (fingerprint, filename, row_count, rows_inserted, "
            "rows_skipped) VALUES (?, ?, ?, ?, ?)",
            (fingerprint, filename, int(row_count), int(rows_inserted), int(rows_skipped)),
        )
        return int(cursor.lastrowid)


def fetch_import_batches(limit: int = 20, db_path: Path | str | None = None) -> list[dict]:
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT id, fingerprint, filename, row_count, rows_inserted, rows_skipped, "
            "imported_at FROM import_batches ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


# --- corrections --------------------------------------------------------------


def save_correction(
    description: str,
    correct_category: str,
    date: str | None = None,
    transaction_id: int | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Persist a user correction so the categorizer can learn from it.

    Corrections are append-only history. Attach ``transaction_id`` when the
    correction is about a specific stored row; the active-label query in
    :func:`fetch_active_corrections` then groups by transaction first and by
    normalized description otherwise. On databases created before that
    column existed the id is stored without it (description keying applies).
    """
    with open_db(db_path) as conn:
        has_tid = "transaction_id" in _table_columns(conn, "corrections")
        if transaction_id is not None and not has_tid:
            transaction_id = None  # graceful degradation on old schemas
        conn.execute(
            "INSERT INTO corrections (description, correct_category, date"
            + (", transaction_id" if has_tid else "")
            + ") VALUES (?, ?, ?" + (", ?" if has_tid else "") + ")",
            (str(description), str(correct_category), date, transaction_id)
            if has_tid
            else (str(description), str(correct_category), date),
        )


def _correction_select(conn: sqlite3.Connection) -> str:
    """SELECT clause for corrections that works with and without the tid column."""
    has_tid = "transaction_id" in _table_columns(conn, "corrections")
    tid_expr = "transaction_id" if has_tid else "NULL AS transaction_id"
    return (
        f"SELECT id, description, correct_category, date, {tid_expr} FROM corrections"
    )


def fetch_corrections(db_path: Path | str | None = None) -> list[dict]:
    """Full append-only correction history (for display / audit)."""
    with open_db(db_path) as conn:
        select = _correction_select(conn)
        rows = conn.execute(select + " ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def fetch_active_corrections(db_path: Path | str | None = None) -> list[dict]:
    """Only the *active* correction per transaction / description key.

    Users can correct the same description several times; the newest
    correction (highest id) wins and older, superseded ones must not be
    treated as current labels during training. History is preserved - this
    is a view, nothing is deleted.
    """
    with open_db(db_path) as conn:
        has_tid = "transaction_id" in _table_columns(conn, "corrections")
        key_expr = (
            "COALESCE(CAST(transaction_id AS TEXT), 'd:' || lower(trim(description)))"
            if has_tid
            else "'d:' || lower(trim(description))"
        )
        select = _correction_select(conn)
        rows = conn.execute(
            select
            + " WHERE id IN ("
            "  SELECT MAX(id) FROM corrections GROUP BY " + key_expr +
            ") ORDER BY id"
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
