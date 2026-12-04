"""Fix 3 - affordability must be read-only.

"Can I afford ...?" never creates or changes a budget; only an explicit
"set a budget" request does.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import db as database
from agent import rule_agent
from db import fetch_budgets, upsert_budget
from tools import finance_tools

AFFORD_QUESTIONS = [
    "Can I afford a 20000 Tk trip next month?",
    "Can I buy a 60000 laptop this month?",
    "Should I buy a 5000 gift for my friend?",
]


def test_afford_plan_never_calls_create_budget():
    state = {
        "question": "Can I afford a 20000 Tk trip next month?",
        "income": 50000.0,
        "intent": "afford",
        "observations": [
            {"tool": "forecast_spending", "ok": True, "total": {"point": 30000, "low": 25000, "high": 35000}},
        ],
    }
    tool, payload = rule_agent.plan_next_tool(state)
    assert tool == "estimate_affordability"
    assert tool != "create_budget"
    assert payload["amount"] == 20000
    assert payload["income"] == 50000.0


def test_estimate_affordability_is_read_only(temp_db):
    upsert_budget("Food", 6000, db_path=temp_db)
    before = fetch_budgets(db_path=temp_db)

    with database.use_db(temp_db):
        result = finance_tools.estimate_affordability_tool(
            amount=20000, category="Travel", income=50000.0
        )

    assert result["ok"] is True
    assert result["read_only"] is True
    assert fetch_budgets(db_path=temp_db) == before, "affordability changed budgets"


def test_affordability_verdicts(temp_db):
    with database.use_db(temp_db):
        yes = finance_tools.estimate_affordability_tool(amount=5000, category="Food", income=50000.0)
        no = finance_tools.estimate_affordability_tool(amount=200000, category="Travel", income=50000.0)
    assert yes["verdict"] == "yes"
    assert no["verdict"] == "probably not"


def test_agent_afford_question_leaves_budgets_untouched(agent, temp_db, seeded_transactions, isolated_env):
    """Regression: the full agent flow must not write any budget row."""
    upsert_budget("Food", 6000, db_path=temp_db)
    upsert_budget("Travel", 3000, db_path=temp_db)
    before = fetch_budgets(db_path=temp_db)

    with database.use_db(temp_db):
        state = agent.run("Can I afford a 20000 Tk trip next month?", income=50000.0)

    after = fetch_budgets(db_path=temp_db)
    assert sorted(map(str, before)) == sorted(map(str, after)), "affordability mutated budgets"
    assert "create_budget" not in [s["tool"] for s in state["steps"]]
    assert "estimate_affordability" in [s["tool"] for s in state["steps"]]
    assert "20,000" in state["answer"], "answer should quote the purchase amount"


def test_explicit_budget_still_works(agent, temp_db, seeded_transactions, isolated_env):
    with database.use_db(temp_db):
        state = agent.run("Set a monthly limit of 6000 for Food.", income=50000.0)

    assert "create_budget" in [s["tool"] for s in state["steps"]]
    budgets = {b["category"]: b["monthly_limit"] for b in fetch_budgets(db_path=temp_db)}
    assert budgets.get("Food") == 6000.0
    assert "6,000" in state["answer"]
