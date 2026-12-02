"""Personal Finance Agent - Streamlit entry point.

Run with:  ``streamlit run app.py``
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

import db as database
from agent.graph import PersonalFinanceAgent
from config import LOW_CONFIDENCE_THRESHOLD
from ml import anomaly
from tools import finance_tools
from ui import anomalies as anomalies_page
from ui import chat
from ui import dashboard as dashboard_page
from ui import forecast as forecast_page

st.set_page_config(page_title="Personal Finance Agent", layout="wide")
st.title("Personal Finance Agent")
st.caption(
    "Upload a bank CSV - get automatic categories, spending forecasts, "
    "anomaly alerts and a chat agent that shows its work."
)

database.init_db()


@st.cache_resource(show_spinner=False)
def get_agent() -> PersonalFinanceAgent:
    """One agent per session (uses Claude when the API key is present)."""
    return PersonalFinanceAgent()


@st.cache_data(show_spinner=False)
def load_transactions_df(date_from: str, date_to: str) -> pd.DataFrame:
    rows = database.fetch_transactions(date_from, date_to)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=["id", "date", "description", "amount", "category", "confidence", "is_confirmed"]
        )
    return frame


@st.cache_data(show_spinner=False)
def score_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    return anomaly.flag_anomalies(df)


def import_rows(rows: list[dict]) -> None:
    """Insert raw rows, auto-categorize and refresh every cache."""
    database.insert_transactions(rows)
    finance_tools.categorize_transactions_tool()
    load_transactions_df.clear()
    score_anomalies.clear()


# --- sidebar -------------------------------------------------------------------

with st.sidebar:
    st.header("1. Data")
    uploaded = st.file_uploader("Bank CSV with columns: date, description, amount", type="csv")
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        missing = {"date", "description", "amount"} - set(frame.columns)
        if missing:
            st.error(f"CSV is missing columns: {', '.join(sorted(missing))}")
        elif st.button(f"Import {len(frame)} transactions"):
            import_rows(frame[["date", "description", "amount"]].to_dict("records"))
            st.success("Imported and categorized.")

    if st.button("Load demo dataset"):
        from data.synthetic_generator import generate_transactions

        demo = generate_transactions(months=18, seed=42)
        import_rows(
            [
                {"date": r["date"], "description": r["description"], "amount": r["amount"]}
                for r in demo
            ]
        )
        st.success(f"Loaded {len(demo)} demo transactions.")

    st.header("2. Filters")
    min_date_s, max_date_s = database.fetch_date_bounds()
    if min_date_s is None:
        st.info("No data yet - upload a CSV or load the demo dataset.")
        st.stop()

    min_d = date.fromisoformat(min_date_s)
    max_d = date.fromisoformat(max_date_s)
    default_from = max(min_d, max_d - timedelta(days=180))
    picked = st.date_input("Period", value=(default_from, max_d), min_value=min_d, max_value=max_d)
    if isinstance(picked, tuple) and len(picked) == 2:
        date_from, date_to = picked
    else:
        date_from, date_to = min_d, max_d

    income = st.number_input("Monthly income", min_value=0.0, value=45000.0, step=1000.0)

    st.header("3. Model")
    if st.button("Re-categorize pending rows"):
        result = finance_tools.categorize_transactions_tool()
        score_anomalies.clear()
        st.success(result["summary"])
    if st.button("Retrain with my corrections"):
        st.success(finance_tools.retrain_categorizer()["summary"])

# --- main area -------------------------------------------------------------------

df = load_transactions_df(date_from.isoformat(), date_to.isoformat())
scored = score_anomalies(df)

low_confidence_rows: list[dict] = []
if not df.empty:
    mask = (
        df["confidence"].notna()
        & (df["confidence"] < LOW_CONFIDENCE_THRESHOLD)
        & (df["is_confirmed"] == 0)
    )
    low_confidence_rows = df[mask].to_dict("records")

tab_dash, tab_forecast, tab_anom, tab_chat = st.tabs(
    ["Dashboard", "Forecast", "Anomalies", "Chat"]
)
with tab_dash:
    dashboard_page.render_dashboard(df, scored, database.fetch_budgets(), income, low_confidence_rows)
with tab_forecast:
    forecast_page.render_forecast(df)
with tab_anom:
    anomalies_page.render_anomalies(scored)
with tab_chat:
    chat.render_chat(get_agent(), income)

st.caption(
    "Personal Finance Agent - TF-IDF/XGBoost ML + plan-act-reflect agent + SQLite. "
    "Educational demo: synthetic data only."
)
