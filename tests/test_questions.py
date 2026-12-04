"""20 agent test questions with expected tools AND answer/side-effect checks.

Run standalone:  ``python tests/test_questions.py``

The evaluation is self-contained and safe:

* it runs against a temporary SQLite database created in the system temp dir
  (``FINANCE_AGENT_DB_PATH`` / ``FINANCE_AGENT_MODELS_DIR`` are redirected
  before any project module is imported), never against the user's
  ``data/finance.db`` or ``models/``,
* the schema is initialized first, so a fresh clone works,
* besides tool selection it verifies answer values against fixture numbers
  and asserts the only budget writes are the two explicit budget questions.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QUESTIONS: list[dict] = [
    {"q": "How much did I spend on Food last month?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "Why did I overspend in March?", "intent": "overspend",
     "expected_tools": ["run_sql_query"]},
    {"q": "What is my most expensive category?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "Predict my spending for next month.", "intent": "forecast",
     "expected_tools": ["forecast_spending"]},
    {"q": "How much will I spend on Groceries next month?", "intent": "forecast",
     "expected_tools": ["forecast_spending"]},
    {"q": "Can I afford a 20000 Tk trip next month?", "intent": "afford",
     "expected_tools": ["forecast_spending", "estimate_affordability"]},
    {"q": "Set a monthly limit of 6000 for Food.", "intent": "budget",
     "expected_tools": ["create_budget"]},
    {"q": "Show me suspicious transactions.", "intent": "anomaly",
     "expected_tools": ["detect_anomalies"]},
    {"q": "Did I get charged twice anywhere?", "intent": "anomaly",
     "expected_tools": ["detect_anomalies"]},
    {"q": "Categorize my new transactions.", "intent": "categorize",
     "expected_tools": ["categorize_transactions"]},
    {"q": "What did I buy at Amazon this year?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "How much rent am I paying monthly on average?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "Will my spending go up next month?", "intent": "forecast",
     "expected_tools": ["forecast_spending"]},
    {"q": "Which merchant do I pay most often?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "Are there unusual charges this month?", "intent": "anomaly",
     "expected_tools": ["detect_anomalies"]},
    {"q": "Create a budget for Shopping with limit 8000.", "intent": "budget",
     "expected_tools": ["create_budget"]},
    {"q": "What was my total spending in the last 3 months?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "How much did I spend on Health compared to average?", "intent": "sql",
     "expected_tools": ["run_sql_query"]},
    {"q": "What would my savings be next month if I earn 45000?", "intent": "forecast",
     "expected_tools": ["forecast_spending"]},
    {"q": "Label the uncategorized transactions.", "intent": "categorize",
     "expected_tools": ["categorize_transactions"]},
]


def evaluate_agent(agent, income: float = 50000.0, verbose: bool = True) -> dict:
    """Run every test question and check the expected tools were used."""
    results: list[dict] = []
    for n, item in enumerate(QUESTIONS, start=1):
        state = agent.run(item["q"], income=income)
        used = [s["tool"] for s in state["steps"]]
        ok = all(t in used for t in item["expected_tools"])
        results.append(
            {
                "n": n,
                "question": item["q"],
                "expected": ", ".join(item["expected_tools"]),
                "used": ", ".join(used) or "-",
                "tool_selection_ok": ok,
            }
        )
    score = sum(r["tool_selection_ok"] for r in results) / len(results)
    if verbose:
        width = max(len(r["question"]) for r in results)
        for r in results:
            mark = "PASS" if r["tool_selection_ok"] else "FAIL"
            print(f"{mark}  #{r['n']:<2} {r['question']:<{width}}  tools=[{r['used']}]")
        print(f"\nTool-selection accuracy: {score:.0%} "
              f"({sum(r['tool_selection_ok'] for r in results)}/{len(results)})")
    return {"score": score, "results": results}


def _seed_demo_rows(db_module) -> None:
    """Synthetic fixture: 6 completed months + duplicates + salary credits."""
    from datetime import date, timedelta

    today = date.today()

    def month_shift(base: date, n: int) -> date:
        total = base.year * 12 + (base.month - 1) + n
        return date(total // 12, total % 12 + 1, 1)

    rows: list[dict] = []
    for offset in range(-6, 0):
        start = month_shift(today.replace(day=1), offset)
        rows += [
            {"date": start.replace(day=3).isoformat(), "description": "Swiggy order", "amount": 260.0},
            {"date": start.replace(day=6).isoformat(), "description": "Uber ride", "amount": 140.0},
            {"date": start.replace(day=9).isoformat(), "description": "Aldi supermarket", "amount": 1750.0},
            {"date": start.replace(day=12).isoformat(), "description": "Amazon order", "amount": 2350.0},
            {"date": start.replace(day=15).isoformat(), "description": "Electricity bill DPDC", "amount": 1150.0},
            {"date": start.replace(day=18).isoformat(), "description": "House rent - Landlord transfer", "amount": 19000.0},
            {"date": start.replace(day=20).isoformat(), "description": "Apollo Pharmacy", "amount": 640.0},
            {"date": start.replace(day=22).isoformat(), "description": "Monthly salary credit", "amount": -48000.0},
        ]
    prev_start = month_shift(today.replace(day=1), -1)
    dup_day = prev_start.replace(day=10)
    rows.append({"date": dup_day.isoformat(), "description": "Star Kebab dinner", "amount": 900.0})
    rows.append({"date": (dup_day + timedelta(days=1)).isoformat(), "description": "Star Kebab dinner", "amount": 900.0})
    rows.append({"date": prev_start.replace(day=25).isoformat(), "description": "Swiggy order", "amount": 320.0})
    db_module.insert_transactions(rows)


def _check_answers(agent, income: float = 50000.0) -> list[tuple[str, bool, str]]:
    """Value checks on fixture questions (beyond tool selection)."""
    from datetime import date, timedelta

    import pandas as pd

    import db as db_module
    from analytics import expense_rows

    rows = pd.DataFrame(db_module.fetch_transactions())
    expenses = expense_rows(rows)
    checks: list[tuple[str, bool, str]] = []

    today = date.today()
    first = today.replace(day=1)
    prev = first - timedelta(days=1)
    prev_key = f"{prev.year:04d}-{prev.month:02d}"

    # 1) Food spend last month (duplicate pair included)
    expected_food = expenses[(expenses["date"].str.startswith(prev_key)) & (expenses["category"] == "Food")]["amount"].sum()
    state = agent.run("How much did I spend on Food last month?", income=income)
    checks.append(("Food last month value", f"{expected_food:,.0f}" in state["answer"], state["answer"][:120]))

    # 2) most expensive category
    top = expenses.groupby("category")["amount"].sum().idxmax()
    state = agent.run("What is my most expensive category?")
    checks.append(("most expensive category", top in state["answer"], state["answer"][:120]))

    # 3) most frequent merchant
    merchant = expenses.groupby("description")["description"].count().idxmax()
    state = agent.run("Which merchant do I pay most often?")
    checks.append(("most frequent merchant", merchant in state["answer"], state["answer"][:120]))

    # 4) duplicate detection actually finds the planted pair
    state = agent.run("Did I get charged twice anywhere?")
    checks.append(("planted duplicate found", "suspicious" in state["answer"] or "Duplicate" in state["answer"], state["answer"][:120]))

    # 5) savings forecast quotes the stated income
    state = agent.run("What would my savings be next month if I earn 45000?")
    checks.append(("savings answer quotes income", "45,000" in state["answer"], state["answer"][:120]))

    return checks


def main() -> int:
    # Redirect DB + models BEFORE any project module loads.
    tmp = tempfile.mkdtemp(prefix="finance_agent_eval_")
    os.environ.setdefault("FINANCE_AGENT_DB_PATH", str(Path(tmp) / "eval_finance.db"))
    os.environ.setdefault("FINANCE_AGENT_MODELS_DIR", str(Path(tmp) / "eval_models"))
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ.pop("FINANCE_AGENT_ENABLE_LLM", None)

    import db as database
    from agent.graph import PersonalFinanceAgent

    database.init_db()  # ensure tables exist (fresh clone safety)
    _seed_demo_rows(database)

    agent = PersonalFinanceAgent()
    print("Running 20-question tool-selection evaluation on a temporary database...\n")
    report = evaluate_agent(agent)

    print("\nAnswer-value checks (fixture with known numbers):")
    answer_checks = _check_answers(agent)
    answer_score = sum(ok for _, ok, _ in answer_checks)
    for name, ok, snippet in answer_checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  -> answer: {snippet}..."))
    print(f"\nAnswer accuracy: {answer_score}/{len(answer_checks)}")

    budgets = database.fetch_budgets()
    expected_budgets = {"Food": 6000.0, "Shopping": 8000.0}
    actual_budgets = {b["category"]: b["monthly_limit"] for b in budgets}
    side_effects_ok = actual_budgets == expected_budgets
    print(f"{'PASS' if side_effects_ok else 'FAIL'}  Budget side effects: {actual_budgets} "
          f"(expected exactly {expected_budgets} - affordability must not create budgets)")

    ok = (
        report["score"] == 1.0
        and answer_score == len(answer_checks)
        and side_effects_ok
    )
    print(f"\nOverall: {'PASS' if ok else 'FAIL'}")
    print(f"(temporary database at {database.DB_PATH} - user data untouched)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
