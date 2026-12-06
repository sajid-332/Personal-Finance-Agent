"""Rule-based fallback agent.

Used when no Claude API key is configured (or the user has not opted in) so
demos always work offline. The rules are deterministic:

* intent detection from keywords (greetings and off-topic messages are
  answered locally without calling any tool),
* a fixed plan per intent (which tool to call next),
* deterministic SQL templates (no free-form SQL generation),
* an answer composed strictly from tool observations, with money formatted
  as currency, counts as plain numbers and explicit no-results messages.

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

# month stems -> number ('nov' also matches 'november', 'sept' -> 'september')
_MONTH_STEMS: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_NUM_TO_NAME = {number: name for name, number in _MONTH_NAMES.items()}

# "November 2025", "nov of 2025", "Sept. 2025" - explicit month + year.
_EXPLICIT_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sept(?:ember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\.?,?\s+(?:of\s+)?(\d{4})\b"
)
# Bare month names only count when a preposition introduces them, so
# "How much may I spend?" is not read as May. Used when no year is given.
_BARE_MONTH_RE = re.compile(
    r"\b(?:in|during|since|of|for)\s+(january|february|march|april|may|"
    r"june|july|august|september|october|november|december)\b"
)
# a plausible year directly after a month name is a date, not an amount
_MONTH_YEAR_PREFIX_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+(?:of\s+)?$"
)
_ISO_MONTH_RE = re.compile(r"\b(\d{4})-(\d{1,2})\b")

# words that make a short message a greeting; anything mentioning finance
# below is never treated as small talk
_GREETING_WORDS = {
    "hello", "hi", "hiya", "hey", "yo", "howdy", "greetings", "good",
    "morning", "afternoon", "evening", "day", "thanks", "thank", "thankyou",
    "you", "bye", "goodbye", "later", "see", "ya", "there", "agent", "again",
    "ok", "okay", "please", "pls", "namaste", "salam", "how", "are", "doing",
    "whats", "up", "help", "me",
}
_FINANCE_KEYWORDS = (
    "spend", "spent", "spending", "expense", "buy", "bought", "pay", "paid",
    "payment", "earn", "income", "salary", "budget", "limit", "save",
    "saving", "forecast", "predict", "anomaly", "suspicious", "fraud",
    "duplicate", "charg", "transaction", "merchant", "afford", "overspend",
    "money", "cash", "credit", "debit", "refund", "balance", "cost", "price",
    "bill", "rent", "grocer", "shopping", "travel", "health",
    "entertainment", "food", "amazon", "categor", "classify", "label",
    "bank", "taka", "wallet",
)

GREETING_REPLY = (
    "Hi! I'm your offline personal-finance assistant. Ask me things like "
    "'How much did I spend on Food last month?', 'Can I afford a 20000 Tk "
    "trip?', 'Show me suspicious transactions' or 'Set a monthly limit of "
    "6000 for Food'."
)
UNSUPPORTED_REPLY = (
    "I'm a personal-finance assistant, so I can only help with questions "
    "about your own transactions - spending, categories, budgets, forecasts "
    "and suspicious charges. Try something like 'What is my most expensive "
    "category?' or 'How much did I spend on Food in November 2025?'."
)

# (intent, keywords) - first match wins, so order matters
INTENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("income", ("my income", "my salary", "how much do i earn", "how much did i earn", "how much i earn", "earnings")),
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


def _mentions_finance(ql: str) -> bool:
    """True when the message talks about money/transactions (lenient check)."""
    return any(keyword in ql for keyword in _FINANCE_KEYWORDS)


def _is_greeting(ql: str) -> bool:
    """A short message made only of small-talk words (never finance ones)."""
    if _mentions_finance(ql):
        return False
    words = re.findall(r"[a-z]+", ql)
    return bool(words) and all(word in _GREETING_WORDS for word in words)


def detect_intent(question: str) -> str:
    """Map a message to an intent.

    Greetings ('hello') and non-financial messages ('What is the capital of
    France?') map to 'greeting' / 'unsupported' - both are answered locally
    without calling any finance tool. Everything else falls through to the
    keyword intents, defaulting to 'sql'.
    """
    ql = question.lower()
    if _is_greeting(ql):
        return "greeting"
    for intent, keywords in INTENT_RULES:
        if any(k in ql for k in keywords):
            return intent
    if not _mentions_finance(ql):
        return "unsupported"
    return "sql"


def _find_category(ql: str) -> str | None:
    for category in CATEGORIES:
        if category.lower() in ql:
            return category
    return None


def _mentioned_month(ql: str) -> str | None:
    """Return 'YYYY-MM' for an explicit month+year, 'last month', or a bare
    named month, else None.

    An explicit year always wins and is used verbatim: 'November 2025'
    queries November 2025 no matter what the current year is.
    """
    today = date.today()
    explicit = _EXPLICIT_MONTH_YEAR_RE.search(ql)
    if explicit:
        number = _MONTH_STEMS[explicit.group(1)[:3]]
        year = int(explicit.group(2))
        if 1900 <= year <= 2100:
            return f"{year:04d}-{number:02d}"
    iso = _ISO_MONTH_RE.search(ql)
    if iso:
        year, month = int(iso.group(1)), int(iso.group(2))
        if 1900 <= year <= 2100 and 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"
    if "last month" in ql:
        previous = today.replace(day=1) - timedelta(days=1)
        return f"{previous.year:04d}-{previous.month:02d}"
    bare = _BARE_MONTH_RE.search(ql)
    if bare:
        number = _MONTH_STEMS[bare.group(1)[:3]]
        year = today.year if today.month >= number else today.year - 1
        return f"{year:04d}-{number:02d}"
    return None


def _human_period(question: str) -> str | None:
    """Human-readable period the user asked about, e.g. 'November 2025'.

    Returns None when the question does not name a specific period; answers
    for period-less questions stay period-less instead of guessing.
    """
    today = date.today()
    ql = question.lower()
    explicit = _EXPLICIT_MONTH_YEAR_RE.search(ql)
    if explicit:
        number = _MONTH_STEMS[explicit.group(1)[:3]]
        year = int(explicit.group(2))
        if 1900 <= year <= 2100:
            return f"{_MONTH_NUM_TO_NAME[number].capitalize()} {year:04d}"
    iso = _ISO_MONTH_RE.search(ql)
    if iso:
        year, month = int(iso.group(1)), int(iso.group(2))
        if 1900 <= year <= 2100 and 1 <= month <= 12:
            return f"{_MONTH_NUM_TO_NAME[month].capitalize()} {year:04d}"
    if "last month" in ql:
        return "last month"
    bare = _BARE_MONTH_RE.search(ql)
    if bare:
        number = _MONTH_STEMS[bare.group(1)[:3]]
        year = today.year if today.month >= number else today.year - 1
        return f"{_MONTH_NUM_TO_NAME[number].capitalize()} {year:04d}"
    if "last 3 months" in ql or "three months" in ql:
        return "the last 3 months"
    return None


def _first_amount(question: str) -> float | None:
    """Parse the first plausible money amount ('6000', '20k', '2,500').

    A plausible year that directly follows a month name ('November 2025') is
    a date, not an amount, and is skipped.
    """
    ql = question.lower()
    for match in re.finditer(r"(\d{1,3}(?:,\d{3})+|\d{3,}|\d{1,2}k)", ql):
        token = match.group(1).replace(",", "")
        prefix = ql[max(0, match.start() - 20) : match.start()]
        if (
            token.isdigit()
            and len(token) == 4
            and 1900 <= int(token) <= 2100
            and _MONTH_YEAR_PREFIX_RE.search(prefix)
        ):
            continue
        if token.endswith("k"):
            return float(token[:-1]) * 1000
        return float(token)
    return None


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
    intent = detect_intent(question)

    if intent == "income":
        # income questions sum money-in rows labelled Income (amount < 0),
        # never expenses; the magnitude is reported positive.
        where = f" AND strftime('%Y-%m', date) = '{month}'" if month else ""
        return (
            "SELECT COUNT(*) AS n, "
            "-SUM(CASE WHEN category = 'Income' THEN amount ELSE 0 END) AS income_total "
            f"FROM transactions WHERE category = 'Income'{where}"
        )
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
    if "total" in ql or "how much did i spend" in ql or "how much have i spent" in ql:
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

    if intent in {"greeting", "unsupported"}:
        # Small talk and off-topic messages never run a finance tool.
        return "answer", {}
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
    if intent in {"greeting", "unsupported"}:
        return True  # answered locally, no tools involved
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


# Result columns are rendered by meaning: money columns as currency, count
# columns as plain numbers, everything else as text. Raw SQL field names are
# never shown to the user.
_MONEY_COLUMNS = {"expense_total", "total", "avg_amount", "amount", "monthly_limit", "limit", "income_total"}
_COUNT_COLUMNS = {"n", "count", "cnt", "times", "row_count", "num_transactions"}
_COLUMN_LABELS = {
    "expense_total": "total spent",
    "total": "total spent",
    "avg_amount": "average amount",
    "amount": "amount",
    "monthly_limit": "monthly limit",
    "income_total": "total income",
    "n": "transactions",
    "count": "transactions",
    "times": "times paid",
    "date": "date",
    "description": "merchant",
    "category": "category",
}


def _format_value(column: str, value) -> str | None:
    """Render one result cell by column meaning; None stays out of answers."""
    col = column.lower()
    if value is None:
        return None
    if col in _COUNT_COLUMNS:
        return f"{int(value):,}"
    if col in _MONEY_COLUMNS:
        return _fmt(float(value))
    return str(value)


def _transactions_phrase(n) -> str:
    count = int(n or 0)
    return f"{count:,} transaction" + ("" if count == 1 else "s")


def _times_phrase(n) -> str:
    count = int(n or 0)
    return f"{count:,} time" + ("" if count == 1 else "s")


def _is_empty_result(observation: dict) -> bool:
    """True when the query matched nothing (no rows, or only NULLs and zeros)."""
    columns = [str(c).lower() for c in observation.get("columns") or []]
    rows = observation.get("rows") or []
    if not rows:
        return True
    for row in rows:
        for col, value in zip(columns, row):
            if value is None:
                continue
            if col in _COUNT_COLUMNS and int(value) == 0:
                continue
            return False
    return True


def _sql_lines(observation: dict) -> list[str]:
    """Readable answer lines for a successful SQL observation.

    Aggregate totals read like sentences ('Total spent ৳1,000 across 2
    transactions'), counts stay plain numbers, and empty results are not
    rendered here (compose_answer writes a friendly no-results line).
    """
    columns = [str(c).lower() for c in observation.get("columns") or []]
    rows = observation.get("rows") or []
    if not rows or _is_empty_result(observation):
        return []

    cols = set(columns)

    def value(row, column):
        return row[columns.index(column)]

    lines: list[str] = []
    for row in rows[:8]:
        if {"expense_total", "n"} <= cols:
            total, n = value(row, "expense_total"), value(row, "n")
            if total is None:
                continue
            phrase = f"Total spent {_fmt(float(total))}"
            if n:
                phrase += f" across {_transactions_phrase(n)}"
            lines.append("- " + phrase)
            continue
        if {"avg_amount", "n"} <= cols:
            avg, n = value(row, "avg_amount"), value(row, "n")
            if avg is None:
                continue
            phrase = f"Average amount {_fmt(float(avg))}"
            if n:
                phrase += f" across {_transactions_phrase(n)}"
            lines.append("- " + phrase)
            continue
        if {"description", "times", "expense_total"} <= cols:
            desc, times, total = value(row, "description"), value(row, "times"), value(row, "expense_total")
            line = f"- {desc} - paid {_times_phrase(times)}"
            if total is not None:
                line += f", total spent {_fmt(float(total))}"
            lines.append(line)
            continue
        if {"category", "expense_total"} <= cols:
            cat, total = value(row, "category"), value(row, "expense_total")
            if total is None:
                continue
            lines.append(f"- {cat}: total spent {_fmt(float(total))}")
            continue
        if {"date", "description", "amount"} <= cols:
            txn_date, desc, amount = value(row, "date"), value(row, "description"), value(row, "amount")
            money = _fmt(-float(amount)) + " (money in)" if float(amount) < 0 else _fmt(float(amount))
            lines.append(f"- {txn_date}: {desc} - {money}")
            continue

        # generic fallback with friendly labels, no raw field names
        parts: list[str] = []
        for col, val in zip(columns, row):
            rendered = _format_value(col, val)
            if rendered is None:
                continue
            label = _COLUMN_LABELS.get(col, col.replace("_", " "))
            parts.append(f"{label} {rendered}")
        if parts:
            lines.append("- " + ", ".join(parts))

    row_count = observation.get("row_count", len(rows))
    if row_count and row_count > 8:
        lines.append(f"... and {row_count - 8} more rows")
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

    if intent == "greeting":
        return GREETING_REPLY
    if intent == "unsupported":
        return UNSUPPORTED_REPLY
    if pending:
        return "I need your confirmation on the question above before I continue."

    lines: list[str] = []

    if intent == "income":
        observation = by_tool.get("run_sql_query")
        if observation and not _is_empty_result(observation):
            columns = [str(c).lower() for c in observation.get("columns") or []]
            rows = observation.get("rows") or []
            if rows and "income_total" in columns:
                total = rows[0][columns.index("income_total")]
                n = rows[0][columns.index("n")] if "n" in columns else None
                if total is not None and float(total) > 0:
                    period = _human_period(state.get("question", ""))
                    phrase = f"You received {_fmt(float(total))} of income"
                    if period:
                        phrase += f" in {period}"
                    if n:
                        phrase += f" across {_transactions_phrase(n)}"
                    lines.append(phrase + " (salary-style money-in; refunds are counted separately).")
                else:
                    lines.append(
                        "No salary-style income transactions are labelled Income yet - "
                        "money-in rows need an Income label to be counted as income."
                    )
        elif observation:
            lines.append(
                "No salary-style income transactions are labelled Income yet - "
                "money-in rows need an Income label to be counted as income."
            )

    if intent in {"forecast", "afford"} and "forecast_spending" in by_tool and intent == "forecast":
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
        # the forecast was already quoted in the summary above; adding the
        # per-category lines would only repeat it
        if not estimate.get("income"):
            forecast = by_tool.get("forecast_spending", {})
            total = forecast.get("total", {})
            if total:
                lines.append(
                    f"(The forecast it is based on: {_fmt(total['point'])} next month, "
                    f"model {total['model']}.)"
                )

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
        observation = by_tool["run_sql_query"]
        period = _human_period(state.get("question", ""))
        if _is_empty_result(observation):
            lines.append(
                f"No matching transactions found for {period or 'that period'}."
                + ("" if period else " Try a different question or add more data.")
            )
        else:
            if period and intent != "income":
                lines.append(f"For {period}:")
            if intent != "income":
                lines.extend(_sql_lines(observation))
            if intent == "overspend":
                lines.extend(_overspend_lines(by_tool["run_sql_query"]))

    if not lines:
        lines.append("I could not compute that from your data yet - try uploading more transactions.")
    return "\n".join(lines)
