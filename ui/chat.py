"""Chat page: the conversational agent with visible tool steps."""
from __future__ import annotations

import streamlit as st

from tools import confirmation

GREETING = (
    "Hi! I can categorize transactions, forecast spending, find suspicious charges and "
    "set budgets. Try: 'Why did I overspend in March?' or 'Can I afford a 20000 Tk trip next month?'"
)


def render_chat(agent, income: float) -> None:
    """Chat UI with an 'Agent steps' expander and confirmation flow."""
    st.subheader("Chat with your finances")
    if agent.llm_enabled:
        st.warning(
            "**External LLM enabled.** Questions and tool observations (which can include "
            "transaction descriptions and amounts) are sent to the Anthropic Claude API. "
            "To keep everything local, remove `ANTHROPIC_API_KEY` or unset "
            "`FINANCE_AGENT_ENABLE_LLM` and restart the app."
        )
    else:
        st.caption(
            "Running fully offline with the rule-based planner - no transaction data "
            "leaves this machine."
        )
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [{"role": "assistant", "content": GREETING}]

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    pending = st.session_state.get("pending_confirmation")
    if pending:
        _render_confirmation(pending)

    prompt = st.chat_input("Ask about spending, forecasts, anomalies or budgets...")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Planning and calling tools..."):
                result = agent.run(prompt, income=income or None)
            st.write(result["answer"])
            _render_steps(result["steps"])
        st.session_state.chat_messages.append({"role": "assistant", "content": result["answer"]})
        st.session_state.last_steps = result["steps"]
        if result["needs_confirmation"]:
            request = next(
                (o for o in result["observations"] if o.get("requires_user")), None
            )
            if request:
                st.session_state.pending_confirmation = request
        st.rerun()

    with st.expander("Agent steps (last run)"):
        _render_steps(st.session_state.get("last_steps", []))

    if st.button("Clear chat"):
        st.session_state.chat_messages = [{"role": "assistant", "content": GREETING}]
        st.session_state.pop("pending_confirmation", None)
        st.session_state.pop("last_steps", None)
        st.rerun()


def _render_steps(steps: list[dict]) -> None:
    """Numbered trace of every tool call in the last run."""
    if not steps:
        st.caption("No tool calls yet.")
        return
    for i, step in enumerate(steps, start=1):
        detail = step.get("summary") or step.get("error") or "done"
        st.markdown(f"**{i}. `{step['tool']}`** - {detail}")


def _render_confirmation(request: dict) -> None:
    """Radio + confirm button; confirmed categories become corrections."""
    st.info(request.get("question", "Please confirm."))
    options = request.get("options") or ["Yes", "No"]
    choice = st.radio("Choose an option", options, key="pending_choice")
    if st.button("Confirm answer"):
        transaction = request.get("transaction")
        outcome = confirmation.apply_confirmation(transaction, choice)
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": outcome["summary"]}
        )
        st.session_state.pop("pending_confirmation", None)
        st.rerun()
