"""Read-only SQL tool - the only way the agent touches the database.

Safety rules enforced here:

* only a single ``SELECT`` statement,
* no comments (``--``, ``/*``), no stacked statements (``;``),
* no write/DDL keywords anywhere in the query,
* every ``FROM`` / ``JOIN`` target must be an allow-listed table,
* results are capped at ``MAX_SQL_ROWS`` rows.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any

from config import MAX_SQL_ROWS
from db import connect

ALLOWED_TABLES = ("transactions", "corrections", "budgets", "agent_logs")

_FORBIDDEN_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
    "pragma",
    "attach",
    "detach",
    "vacuum",
    "reindex",
    "grant",
)

_TABLE_RE = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)


def validate_select(sql: str) -> str:
    """Validate a read-only query and return the cleaned SQL string."""
    cleaned = " ".join(sql.strip().rstrip(";").split())
    lowered = cleaned.lower()

    if not lowered.startswith("select"):
        raise ValueError("Only SELECT queries are allowed.")
    if ";" in cleaned:
        raise ValueError("Only a single statement is allowed.")
    if "--" in cleaned or "/*" in cleaned:
        raise ValueError("SQL comments are not allowed.")
    blocked = [k for k in _FORBIDDEN_KEYWORDS if k in lowered]
    if blocked:
        raise ValueError(f"Blocked keyword(s) in query: {', '.join(sorted(set(blocked)))}")

    tables = _TABLE_RE.findall(cleaned)
    if not tables:
        raise ValueError("Query must read from an allowed table.")
    unknown = [t for t in tables if t.lower() not in ALLOWED_TABLES]
    if unknown:
        raise ValueError(f"Table(s) not allowed: {', '.join(sorted(set(unknown)))}")
    return cleaned


def run_sql_query(sql: str, db_path: Any = None) -> dict:
    """Execute a validated SELECT and return columns + rows as plain lists."""
    query = validate_select(sql)
    if "limit" not in query.lower():
        query += f" LIMIT {MAX_SQL_ROWS}"

    conn = connect(db_path)
    try:
        cursor = conn.execute(query)
        columns = [description[0] for description in cursor.description or []]
        rows = cursor.fetchmany(MAX_SQL_ROWS)
        truncated = cursor.fetchone() is not None
    except sqlite3.Error as exc:
        raise ValueError(f"SQL error: {exc}") from exc
    finally:
        conn.close()

    return {
        "tool": "run_sql_query",
        "ok": True,
        "sql": query,
        "columns": columns,
        "rows": [list(row) for row in rows],
        "row_count": len(rows),
        "truncated": truncated,
    }
