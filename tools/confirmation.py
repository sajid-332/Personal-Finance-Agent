"""Human-in-the-loop confirmation tool.

When the agent is not sure (e.g. a low-confidence category or a vague budget
request) it pauses instead of guessing. The UI renders the request, and the
user's answer is persisted as a correction so the categorizer learns from it.
"""
from __future__ import annotations

from config import CATEGORIES
from db import save_correction, update_transaction_category


def build_confirmation(
    question: str,
    options: list[str] | None = None,
    transaction: dict | None = None,
) -> dict:
    """Create a confirmation request payload for the UI to render."""
    return {
        "tool": "ask_user_confirmation",
        "ok": True,
        "requires_user": True,
        "question": question,
        "options": options or ["Yes", "No"],
        "transaction": transaction,
        "summary": f"Asked the user: {question}",
    }


def apply_confirmation(transaction: dict | None, chosen_category: str) -> dict:
    """Persist the user's decision and record it as a training correction.

    The correction is stored against the transaction id when available, so
    retraining can pick the newest label per transaction (see
    ``db.fetch_active_corrections``).
    """
    if transaction:
        update_transaction_category(int(transaction["id"]), chosen_category, 1.0, 1, source="user")
        save_correction(
            transaction["description"],
            chosen_category,
            transaction.get("date"),
            transaction_id=int(transaction["id"]),
        )
        return {
            "tool": "ask_user_confirmation",
            "ok": True,
            "applied": True,
            "category": chosen_category,
            "summary": (
                f"Thanks - '{transaction['description']}' is now filed under "
                f"{chosen_category}. I stored the correction and will learn from it."
            ),
        }
    return {"tool": "ask_user_confirmation", "ok": True, "applied": False, "summary": "Noted, thanks!"}


def category_options() -> list[str]:
    """The canonical category list offered in confirmation dialogs."""
    return list(CATEGORIES)
