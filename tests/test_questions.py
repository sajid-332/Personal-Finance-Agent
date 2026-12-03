"""20 agent test questions with the tools we expect to be selected.

Run standalone:  ``python tests/test_questions.py``
The evaluator prints a PASS/FAIL line per question plus the overall
tool-selection accuracy - this is the "Agent" part of the project report.
"""
from __future__ import annotations

import sys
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
     "expected_tools": ["forecast_spending"]},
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


if __name__ == "__main__":
    import db as database

    from agent.graph import PersonalFinanceAgent

    database.init_db()  # ensure tables exist when run before the app
    evaluate_agent(PersonalFinanceAgent())
