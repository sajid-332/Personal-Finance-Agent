"""Agent memory: user corrections, budget goals, chat history and logs.

Long-term memory (corrections, budgets, interaction logs) is persisted in
SQLite; :class:`ChatMemory` keeps the rolling short-term conversation for a
single Streamlit session.
"""
from __future__ import annotations

from db import (
    add_agent_log,
    fetch_agent_logs,
    fetch_budgets,
    fetch_corrections,
    init_db,
    save_correction,
    upsert_budget,
)

# --- long-term memory (SQLite backed) ------------------------------------------


def ensure_schema() -> None:
    """Create tables when missing (idempotent; respects the active test DB)."""
    init_db()


def remember_correction(description: str, correct_category: str, date: str | None = None) -> None:
    """Store a user correction - the categorizer trains on these."""
    save_correction(description, correct_category, date)


def known_corrections() -> list[dict]:
    return fetch_corrections()


def remember_budget(category: str, monthly_limit: float) -> None:
    """Persist a budget goal (upsert per category)."""
    upsert_budget(category, monthly_limit)


def known_budgets() -> list[dict]:
    return fetch_budgets()


def log_interaction(question: str, tools_used: str, answer: str) -> None:
    """Append one question/answer/tool trace to agent_logs for evaluation."""
    add_agent_log(question, tools_used, answer)


def recent_logs(limit: int = 20) -> list[dict]:
    return fetch_agent_logs(limit)


# --- short-term memory (per session) ---------------------------------------------


class ChatMemory:
    """Rolling conversation window kept in memory for one session."""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._turns: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self._turns.append({"role": role, "content": content})
        if len(self._turns) > self.max_turns * 2:
            self._turns = self._turns[-self.max_turns * 2 :]

    def as_list(self) -> list[dict]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns = []
