"""Plan-act-reflect agent loop (LangGraph when available, plain loop otherwise).

Flow per question:

    plan (LLM or rules) -> act (execute one tool) -> reflect
        -> more info needed? plan again (max 5 tool calls)
        -> enough evidence / user confirmation needed? answer

The agent may only quote numbers from tool observations. When the Claude API
key is absent, every decision falls back to the deterministic rule agent.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Callable, TypedDict

from config import ENABLE_LLM_ENV, LOW_CONFIDENCE_THRESHOLD, MAX_TOOL_CALLS
from agent import memory, prompts, rule_agent
from tools import confirmation, finance_tools, sql_tool

logger = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency
    from langgraph.graph import END, START, StateGraph

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

try:  # pragma: no cover - optional dependency
    import anthropic

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


class AgentState(TypedDict, total=False):
    """Shared state flowing through the loop / graph nodes."""

    question: str
    income: float | None
    intent: str
    steps: list[dict]
    observations: list[dict]
    answer: str
    needs_confirmation: bool
    tool_calls_used: int
    next_action: dict


TOOL_REGISTRY: dict[str, Callable[[dict], dict]] = {
    "run_sql_query": lambda inp: sql_tool.run_sql_query((inp or {}).get("sql", "")),
    "categorize_transactions": lambda inp: finance_tools.categorize_transactions_tool(),
    "forecast_spending": lambda inp: finance_tools.forecast_spending_tool(
        category=(inp or {}).get("category")
    ),
    "detect_anomalies": lambda inp: finance_tools.detect_anomalies_tool(),
    "estimate_affordability": lambda inp: finance_tools.estimate_affordability_tool(
        amount=(inp or {}).get("amount", 0),
        category=(inp or {}).get("category"),
        income=(inp or {}).get("income"),
    ),
    "create_budget": lambda inp: finance_tools.create_budget_tool(
        (inp or {}).get("category", "Others"), (inp or {}).get("monthly_limit", 0)
    ),
    "ask_user_confirmation": lambda inp: confirmation.build_confirmation(**(inp or {})),
}


class PersonalFinanceAgent:
    """Top-level entry point: ``agent.run("Why did I overspend in March?")``.

    Claude mode is doubly opt-in: it requires both ``ANTHROPIC_API_KEY`` and
    ``FINANCE_AGENT_ENABLE_LLM=1`` in the environment. Without them the agent
    runs entirely offline with the deterministic rule planner, and no
    transaction data ever leaves the machine.
    """

    def __init__(self, use_llm: bool = True) -> None:
        self._use_llm = bool(
            use_llm
            and HAS_ANTHROPIC
            and os.getenv("ANTHROPIC_API_KEY")
            and os.getenv(ENABLE_LLM_ENV) == "1"
        )
        self._client = anthropic.Anthropic() if self._use_llm else None

    @property
    def llm_enabled(self) -> bool:
        """True when questions/observations go to the external Claude API."""
        return self._use_llm

    # --- LLM helpers ------------------------------------------------------

    def _call_claude(self, prompt: str, max_tokens: int = 400) -> str | None:
        if not self._client:
            return None
        try:
            message = self._client.messages.create(
                model=os.getenv("AGENT_MODEL", "claude-3-5-haiku-latest"),
                max_tokens=max_tokens,
                system=prompts.format_system_prompt(
                    MAX_TOOL_CALLS, LOW_CONFIDENCE_THRESHOLD
                ),
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text
        except Exception as exc:  # noqa: BLE001 - any failure falls back to rules
            logger.warning("Claude call failed, falling back to rules: %s", exc)
            return None

    def _llm_plan(self, state: AgentState) -> tuple[str, dict] | None:
        raw = self._call_claude(
            prompts.PLAN_PROMPT.format(
                question=state["question"],
                observations=json.dumps(state.get("observations", []), default=str)[:4000],
            )
        )
        if not raw:
            return None
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        try:
            decision = json.loads(match.group(0))
            tool = decision.get("tool", "answer")
            if tool != "answer" and tool not in TOOL_REGISTRY:
                return None
            return tool, decision.get("input") or {}
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def _llm_answer(self, state: AgentState) -> str | None:
        return self._call_claude(
            prompts.ANSWER_PROMPT.format(
                question=state["question"],
                observations=json.dumps(state.get("observations", []), default=str)[:6000],
            ),
            max_tokens=700,
        )

    # --- nodes ------------------------------------------------------------

    def _plan_next(self, state: AgentState) -> tuple[str, dict]:
        if self._use_llm:
            planned = self._llm_plan(state)
            if planned:
                return planned
        return rule_agent.plan_next_tool(state)

    def _execute(self, name: str, tool_input: dict) -> dict:
        try:
            return TOOL_REGISTRY[name](tool_input)
        except Exception as exc:  # noqa: BLE001 - tool errors become observations
            return {"tool": name, "ok": False, "error": str(exc)}

    def _compose_answer(self, state: AgentState) -> str:
        if self._use_llm:
            text = self._llm_answer(state)
            if text:
                return text
        return rule_agent.compose_answer(state)

    # --- plain loop ---------------------------------------------------------

    def run(self, question: str, income: float | None = None) -> AgentState:
        """Execute the full plan-act-reflect loop for one question."""
        # Make sure the schema exists (fresh clone / fresh test database):
        # CREATE TABLE IF NOT EXISTS is idempotent and never alters data.
        memory.ensure_schema()
        state: AgentState = {
            "question": question,
            "income": rule_agent.parse_income(question) or income,
            "intent": rule_agent.detect_intent(question),
            "steps": [],
            "observations": [],
            "answer": "",
            "needs_confirmation": False,
            "tool_calls_used": 0,
            "next_action": None,
        }
        # Greetings and off-topic messages are answered locally: no finance
        # tool runs and (in Claude mode) nothing is sent to the external API.
        if state["intent"] in {"greeting", "unsupported"}:
            state["answer"] = rule_agent.compose_answer(state)
            memory.log_interaction(
                question, json.dumps([s["tool"] for s in state["steps"]]), state["answer"]
            )
            return state
        while state["tool_calls_used"] < MAX_TOOL_CALLS:
            name, tool_input = self._plan_next(state)
            if name == "answer":
                break
            observation = self._execute(name, tool_input)
            state["observations"].append(observation)
            state["steps"].append(
                {
                    "tool": name,
                    "input": tool_input,
                    "summary": observation.get("summary") or observation.get("error", ""),
                }
            )
            state["tool_calls_used"] += 1
            if observation.get("requires_user"):
                state["needs_confirmation"] = True
                break
            if rule_agent.enough_evidence(state):
                break

        state["answer"] = self._compose_answer(state)
        memory.log_interaction(
            question, json.dumps([s["tool"] for s in state["steps"]]), state["answer"]
        )
        return state

    # --- LangGraph build ------------------------------------------------------

    def as_langgraph(self):
        """Compile the same loop as a LangGraph StateGraph (for visualisation)."""
        if not HAS_LANGGRAPH:
            raise RuntimeError("langgraph is not installed - use run() instead.")

        def plan_node(state: AgentState) -> AgentState:
            name, tool_input = self._plan_next(state)
            return {**state, "next_action": {"tool": name, "input": tool_input}}

        def act_node(state: AgentState) -> AgentState:
            action = state.get("next_action") or {"tool": "answer", "input": {}}
            name = action["tool"]
            observation = self._execute(name, action.get("input") or {})
            observations = list(state.get("observations", []))
            steps = list(state.get("steps", []))
            observations.append(observation)
            steps.append(
                {
                    "tool": name,
                    "input": action.get("input") or {},
                    "summary": observation.get("summary") or observation.get("error", ""),
                }
            )
            return {
                **state,
                "observations": observations,
                "steps": steps,
                "tool_calls_used": int(state.get("tool_calls_used", 0)) + 1,
                "needs_confirmation": bool(observation.get("requires_user")),
            }

        def answer_node(state: AgentState) -> AgentState:
            return {**state, "answer": self._compose_answer(state)}

        def route_after_plan(state: AgentState) -> str:
            action = state.get("next_action") or {}
            if action.get("tool") == "answer" or state.get("tool_calls_used", 0) >= MAX_TOOL_CALLS:
                return "answer"
            return "act"

        def route_after_act(state: AgentState) -> str:
            if state.get("needs_confirmation") or rule_agent.enough_evidence(state):
                return "answer"
            return "plan"

        graph = StateGraph(AgentState)
        graph.add_node("plan", plan_node)
        graph.add_node("act", act_node)
        graph.add_node("answer", answer_node)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", route_after_plan, {"act": "act", "answer": "answer"})
        graph.add_conditional_edges("act", route_after_act, {"plan": "plan", "answer": "answer"})
        graph.add_edge("answer", END)
        return graph.compile()
