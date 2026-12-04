"""Rule-based fallback agent.

Used when no Claude API key is configured (or the user has not opted in) so
demos always work offline. The rules are deterministic:

* intent detection from keywords,
* a fixed plan per intent (which tool to call next),
* deterministic SQL templates (no free-form SQL generation),
* an answer composed strictly from tool observations.

Affordability questions are answered with the read-only
``estimate_affordability`` tool; budgets are only touched when the user
explicitly asks to set or change one.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

from config import CATEGORIES, CURRENCY
from db import fetch_budgets

_MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

# (intent, keywords) - first match wins, so order matters
INTENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("afford", ("afford", "can i buy", "should i buy")),
    ("budget", ("set a budget", "set a limit", "monthly limit", "budget for", "create a budget", "limit for")),
    ("anomaly", ("anomaly", "suspicious", "fraud", "unusual", "weird", "duplicate", "charged twice", "double charge")),
    ("categorize", ("categorize", "categorise", "classify", "label")),
    ("forecast", ("forecast", "predict", "next month", "going up", "expected to spend")),
    ("overspend", ("overspend", "why did i spend", "too much")),
]

# purchase keywords -> the budget category the purchase belongs to
_PURPOSE_MAP = {
    "trip": "Travel", "tour": "Travel", "vacation": "Travel", "holiday": "Travel",
    "laptop": "Shopping", "phone": "Shopping", "gift": "Shopping", "shopping": "Shopping",
}

# Spending sums ignore money-in rows: expenses are positive amounts, income
# and refunds are negative. Every spend total uses this SQL expression.
_EXPENSE_SUM = "SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END)"


def detect_intent(question: str) -> str:
    """Map a question to one of the known intents (default: 'sql')."""
    ql = question.lower()
    for intent, keywords in INTENT_RULES:
        if any(k in ql for k in keywords):
            return intent
    return "sql"


def _find_category(ql: str) -> str | None:
    for category in CATEGORIES:
        if category.lower() in ql:
            return category
    return None


def _mentioned_month(ql: str) -> str | None:
    """Return 'YYYY-MM' for 'last month' or a named month, else None."""
    today = date.today()
    if "last month" in ql:
        previous = today.replace(day=1) - timedelta(days=1)
        return f"{previous.year:04d}-{previous.month:02d}"
    for name, number in _MONTH_NAMES.items():
        if name in ql:
            year = today.year if today.month >= number else today.year - 1
            return f"{year:04d}-{number:02d}"
    return None


def _first_amount(question: str) -> float | None:
    """Parse the first plausible money amount ('6000', '20k', '2,500')."""
    match = re.search(r"(\d{1,3}(?:,\d{3})+|\d{3,}|\d{1,2}k)", question.lower())
    if not match:
        return None
    token = match.group(1).replace(",", "")
    if token.endswith("k"):
        return float(token[:-1]) * 1000
    return float(token)


def parse_income(question: str) -> float | None:
    """Extract '... if I earn 45000' style income mentions."""
    match = re.search(r"earn(?:s|ing)?\s*(?:about|around)?\s*([\d,]{3,})", question.lower())
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def _parse_budget(question: str) -> dict | None:
    """Extract (category, amount) from 'Set a monthly limit of 6000 for Food'."""
    amount = _first_amount(question)
    if amount is None or amount <= 0:
        return None
    category = _find_category(question.lower())
    if category is None:
        return None
    return {"category": category, "monthly_limit": amount}


def _parse_purchase(question: str) -> dict | None:
    """Extract (amount, purpose-category) from 'Can I afford a 20k trip?'."""
    amount = _first_amount(question)
    if amount is None or amount <= 0:
        return None
    ql = question.lower()
    for keyword, category in _PURPOSE_MAP.items():
        if keyword in ql:
            return {"amount": amount, "category": category}
    return {"amount": amount, "category": "Shopping"}


# --- SQL templates -----------------------------------------------------------------

# Note: this month's rows are still incomplete, so 'last month' style filters
# use explicit month strings; totals only sum expense rows (amount > 0).


def build_sql(question: str) -> str:
    """Deterministic SQL for the question - the agent never writes SQL freely."""
    ql = question.lower()
    month = _mentioned_month(ql)
    category = _find_category(ql)

    if "most expensive" in ql or "most spent" in ql:
        return (f"SELECT category, {_EXPENSE_SUM} AS expense_total FROM transactions "
                "GROUP BY category ORDER BY expense_total DESC LIMIT 3")
    if "most often" in ql or "merchant" in ql:
        return ("SELECT description, COUNT(*) AS times, "
                f"{_EXPENSE_SUM} AS expense_total FROM transactions "
                "GROUP BY description ORDER BY times DESC LIMIT 5")
    if "amazon" in ql or "what did i buy" in ql:
        return ("SELECT date, description, amount FROM transactions "
                "WHERE description LIKE '%amazon%' ORDER BY date DESC LIMIT 10")

    where: list[str] = []
    if category:
        where.append(f"category = '{category}'")
    if month:
        where.append(f"strftime('%Y-%m', date) = '{month}'")
    if "last 3 months" in ql or "three months" in ql:
        where.append("date >= date('now', '-3 months')")
    clause = (" WHERE " + " AND ".join(where)) if where else ""

    if "average" in ql:
        target = f"category = '{category}'" if category else "amount > 0"
        return f"SELECT AVG(amount) AS avg_amount, COUNT(*) AS n FROM transactions WHERE {target}"
    if category:
        return (f"SELECT {_EXPENSE_SUM} AS expense_total, COUNT(*) AS n "
                f"FROM transactions{clause}")
    if "total" in ql:
        return (f"SELECT {_EXPENSE_SUM} AS expense_total, COUNT(*) AS n "
                f"FROM transactions{clause}")
    return (f"SELECT category, {_EXPENSE_SUM} AS expense_total FROM transactions" + clause +
            " GROUP BY category ORDER BY expense_total DESC LIMIT 8")


# --- planning -----------------------------------------------------------------------


def plan_next_tool(state: dict) -> tuple[str, dict]:
    """Return (tool_name, tool_input) for the next step of the fixed plan.

    Planning looks at every tool that was *attempted* (successful or not) so
    a failing tool is never called twice in a row; the evidence check in
    :func:`enough_evidence` still only counts successful observations.
    """
    intent = state.get("intent", "sql")
    question = state.get("question", "")
    attempted = {o.get("tool") for o in state.get("observations", [])}

    if intent == "categorize" and "categorize_transactions" not in attempted:
        return "categorize_transactions", {}
    if intent == "anomaly" and "detect_anomalies" not in attempted:
        return "detect_anomalies", {}
    if intent == "forecast" and "forecast_spending" not in attempted:
        category = _find_category(question.lower())
        return "forecast_spending", {"category": category}
    if intent == "budget":
        parsed = _parse_budget(question)
        if parsed and "create_budget" not in attempted:
            return "create_budget", parsed
        if "ask_user_confirmation" not in attempted:
            return "ask_user_confirmation", {
                "question": "Which category and monthly limit should I set? "
                            "For example: 'Set a monthly limit of 6000 for Food'.",
                "options": list(CATEGORIES),
            }
        return "answer", {}
    if intent == "afford":
        if "forecast_spending" not in attempted:
            return "forecast_spending", {}
        if state.get("income") is None:
            return "answer", {}
        purchase = _parse_purchase(question)
        if purchase and "estimate_affordability" not in attempted:
            # Read-only affordability check - budgets are never touched here.
            return "estimate_affordability", {
                "amount": purchase["amount"],
                "category": purchase["category"],
                "income": state.get("income"),
            }
        return "answer", {}
    if "run_sql_query" not in attempted:
        return "run_sql_query", {"sql": build_sql(question)}
    return "answer", {}


def enough_evidence(state: dict) -> bool:
    """True when the intent's core tool already produced an observation."""
    intent = state.get("intent", "sql")
    done = {o.get("tool") for o in state.get("observations", []) if o.get("ok")}
    if intent == "categorize":
        return "categorize_transactions" in done
    if intent == "anomaly":
        return "detect_anomalies" in done
    if intent == "forecast":
        return "forecast_spending" in done
    if intent == "budget":
        return "create_budget" in done or "ask_user_confirmation" in done
    if intent == "afford":
        if "forecast_spending" not in done:
            return False
        if state.get("income") is None:
            return True
        # with income known, the affordability verdict also needs the
        # read-only estimate (when a purchase can be parsed from the question)
        return "estimate_affordability" in done or _parse_purchase(state.get("question", "")) is None
    return "run_sql_query" in done


# --- answering ------------------------------------------------------------------------
def _fmt(amount: float) -> str:
    return f"{CURRENCY}{amount:,.0f}"


def _sql_lines(observation: dict) -> list[str]:
    columns = observation.get("columns") or []
    rows = observation.get("rows") or []
    if not rows:
        return ["The query returned no rows - maybe there is no data for that period."]

    def cell(value) -> str:
        if isinstance(value, (int, float)):
            return _fmt(float(value))
        return str(value)

    lines = []
    for row in rows[:8]:
        lines.append("- " + ", ".join(f"{c}: {cell(v)}" for c, v in zip(columns, row)))
    if len(rows) > 8:
        lines.append(f"... and {len(rows) - 8} more rows")
    return lines


def _overspend_lines(observation: dict) -> list[str]:
    rows = observation.get("rows") or []
    if not rows:
        return []
    lines = [f"Your biggest spend that month was {rows[0][0]} at {_fmt(float(rows[0][1]))}."]
    for budget in fetch_budgets():
        for row in rows:
            if row[0] == budget["category"] and float(row[1]) > budget["monthly_limit"]:
                excess = float(row[1]) - budget["monthly_limit"]
                lines.append(
                    f"- {budget['category']} exceeded its "
                    f"{_fmt(budget['monthly_limit'])} budget by {_fmt(excess)}."
                )
    return lines


def compose_answer(state: dict) -> str:
    """Build the final answer strictly from observation payloads."""
    intent = state.get("intent", "sql")
    observations = state.get("observations", [])
    pending = state.get("needs_confirmation", False)
    by_tool = {o.get("tool"): o for o in observations if o.get("ok")}

    if pending:
        return "I need your confirmation on the question above before I continue."

    lines: list[str] = []

    if intent in {"forecast", "afford"} and "forecast_spending" in by_tool:
        forecast = by_tool["forecast_spending"]
        total = forecast.get("total", {})
        if total:
            lines.append(
                f"Next month you are likely to spend about {_fmt(total['point'])} "
                f"(range {_fmt(total['low'])} - {_fmt(total['high'])}), "
                f"based on your history (model: {total['model']})."
            )
        for cat, detail in list(forecast.get("by_category", {}).items())[:3]:
            lines.append(f"- {cat}: ~{_fmt(detail['point'])}")
        income = state.get("income")
        if income and total:
            savings = income - total["point"]
            lines.append(f"With a monthly income of {_fmt(income)}, that leaves about {_fmt(savings)} to save.")

    if intent == "afford" and "estimate_affordability" in by_tool:
        estimate = by_tool["estimate_affordability"]
        lines.append(estimate.get("summary", "Affordability check done."))
        lines.append("(Read-only check - no budget was saved or changed.)")

    if intent == "anomaly" and "detect_anomalies" in by_tool:
        anomalies = by_tool["detect_anomalies"]
        if anomalies.get("count", 0) == 0:
            lines.append("I checked every transaction - nothing looks suspicious right now.")
        else:
            lines.append(f"I found {anomalies['count']} suspicious transaction(s):")
            for item in anomalies.get("items", [])[:5]:
                lines.append(f"- {item['date']}: {item['description']} - {_fmt(item['amount'])} ({item['reason']})")
            lines.append("A flag is a review signal, not proof of fraud - check each one yourself.")

    if intent == "categorize" and "categorize_transactions" in by_tool:
        result = by_tool["categorize_transactions"]
        lines.append(result.get("summary", "Categorization done."))
        for item in result.get("low_confidence", [])[:5]:
            lines.append(
                f"- {item['description']} -> guessed {item['category']} "
                f"({item['confidence']:.0%}) - please confirm"
            )

    if intent == "budget" and "create_budget" in by_tool:
        budget = by_tool["create_budget"]
        lines.append(f"Done - {budget['category']} now has a monthly limit of {_fmt(budget['monthly_limit'])}.")

    if "run_sql_query" in by_tool:
        lines.extend(_sql_lines(by_tool["run_sql_query"]))
        if intent == "overspend":
            lines.extend(_overspend_lines(by_tool["run_sql_query"]))

    if not lines:
        lines.append("I could not compute that from your data yet - try uploading more transactions.")
    return "\n".join(lines)
