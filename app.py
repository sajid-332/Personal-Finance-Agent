"""Personal Finance Agent - Streamlit entry point.

Run with:  ``streamlit run app.py``

This is a single-user, local demo app: one SQLite file, no authentication,
no concurrency hardening. Do not use it with real production bank data.
"""
from __future__ import annotations

import os

from datetime import date, timedelta

import pandas as pd
import streamlit as st

import db as database
from agent.graph import PersonalFinanceAgent
from config import DEMO_DATA_DIR, ENABLE_LLM_ENV, LOW_CONFIDENCE_THRESHOLD
from ml import anomaly
from tools import finance_tools
from tools.importer import import_rows
from ui import anomalies as anomalies_page
from ui import chat
from ui import dashboard as dashboard_page
from ui import forecast as forecast_page

st.set_page_config(page_title="Personal Finance Agent", layout="wide")
st.title("Personal Finance Agent")
st.caption(
    "Upload a bank statement to get automatic categories, spending forecasts, "
    "anomaly alerts and a chat agent that shows its work. Your data stays on "
    "this machine unless you explicitly turn on the external LLM option."
)

database.init_db()


@st.cache_resource(show_spinner=False)
def get_agent() -> PersonalFinanceAgent:
    """One agent per session (uses Claude only when explicitly opted in)."""
    return PersonalFinanceAgent()


@st.cache_data(show_spinner=False)
def load_transactions_df(date_from: str, date_to: str) -> pd.DataFrame:
    rows = database.fetch_transactions(date_from, date_to)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=["id", "date", "description", "amount", "category", "confidence",
                     "is_confirmed", "category_source"]
        )
    return frame


@st.cache_data(show_spinner=False)
def score_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    return anomaly.flag_anomalies(df)


def import_rows_and_refresh(rows: list[dict], filename: str | None = None) -> dict:
    """Idempotent import, auto-categorize and refresh every cache."""
    result = import_rows(rows, filename=filename)
    categorize_result = finance_tools.categorize_transactions_tool()
    result["review_inflows"] = categorize_result.get("review_inflows", [])
    load_transactions_df.clear()
    score_anomalies.clear()
    return result


def _show_import_result(result: dict) -> None:
    if result["already_imported"]:
        st.info(result["summary"])
    else:
        st.success(result["summary"])
        if result["ambiguous_duplicates"]:
            st.warning(
                "Possible double charges inside the file (kept, not silently dropped): "
                + "; ".join(
                    f"{d['date']} {d['description']} ({d['amount']})"
                    for d in result["ambiguous_duplicates"][:5]
                )
            )
    review_inflows = result.get("review_inflows") or []
    if review_inflows:
        st.warning(
            f"{len(review_inflows)} money-in row(s) are neither salary-like nor "
            "refund-like - the dashboard lists them for your review instead of guessing."
        )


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
            result = import_rows_and_refresh(
                frame[["date", "description", "amount", "category"]].to_dict("records")
                if "category" in frame.columns
                else frame[["date", "description", "amount"]].to_dict("records"),
                filename=getattr(uploaded, "name", None),
            )
            _show_import_result(result)

    demo_files = sorted(
        p.name for p in DEMO_DATA_DIR.glob("*.csv")
    ) if DEMO_DATA_DIR.exists() else []
    if demo_files:
        demo_choice = st.selectbox("Demo dataset (synthetic)", demo_files)
        if st.button(f"Load demo dataset: {demo_choice}"):
            demo_frame = pd.read_csv(DEMO_DATA_DIR / demo_choice)
            result = import_rows_and_refresh(
                demo_frame[["date", "description", "amount", "category"]].to_dict("records"),
                filename=demo_choice,
            )
            _show_import_result(result)
    else:
        st.caption("No demo datasets found - run `make demo` to generate them.")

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
    st.caption(
        "**Re-categorize pending rows** fills in categories only for transactions "
        "that have none - your confirmed categories are never overwritten.\n"
        "**Retrain with my corrections** rebuilds the model from your labelled "
        "data and corrections; the confidence it shows is calibrated against "
        "held-out data, so it estimates how likely a prediction is correct. "
        "Existing transactions keep their categories."
    )
    if st.button("Re-categorize pending rows"):
        result = finance_tools.categorize_transactions_tool()
        score_anomalies.clear()
        load_transactions_df.clear()  # the dashboard must show the new categories
        st.success(
            f"Categorized {result['categorized']} transaction(s). "
            f"{len(result['low_confidence'])} need your confirmation (below 70% confidence) - "
            "they appear in 'Needs your confirmation' on the Dashboard."
        )
        review = result.get("review_inflows") or []
        if review:
            st.warning(
                f"{len(review)} money-in row(s) are neither salary-like nor "
                "refund-like - the dashboard lists them for your review instead of guessing."
            )

    include_demo = st.checkbox("Include demo datasets in retraining", value=False)
    if st.button("Retrain with my corrections"):
        result = finance_tools.retrain_categorizer(include_demo=include_demo)
        st.success(
            f"Retrained on {result['rows']:,} rows at {result['trained_at']}. "
            "The new model applies the next time you categorize pending rows."
        )
        model = finance_tools._get_model()
        st.caption(
            f"Current model: trained on {model.trained_rows:,} rows at {result['trained_at']}."
        )

    if os.getenv("ANTHROPIC_API_KEY"):
        st.warning(
            "ANTHROPIC_API_KEY is set. Claude stays **off** unless you also set "
            f"`{ENABLE_LLM_ENV}=1`; when on, your questions and tool observations "
            "(descriptions, amounts) are sent to Anthropic."
        )

# --- main area -------------------------------------------------------------------

df = load_transactions_df(date_from.isoformat(), date_to.isoformat())
scored = score_anomalies(df)

low_confidence_rows: list[dict] = []
review_inflow_rows: list[dict] = []
if not df.empty:
    mask = (
        df["confidence"].notna()
        & (df["confidence"] < LOW_CONFIDENCE_THRESHOLD)
        & (df["is_confirmed"] == 0)
    )
    low_confidence_rows = df[mask].to_dict("records")
    # money-in rows still waiting for an income/refund decision
    if "transaction_type" in df.columns and "category" in df.columns:
        inflow_pending = df[
            (df["amount"] < 0)
            & (df["transaction_type"].isna())
            & (df["category"].isna())
        ]
        review_inflow_rows = inflow_pending.to_dict("records")

tab_dash, tab_forecast, tab_anom, tab_chat = st.tabs(
    ["Dashboard", "Forecast", "Anomalies", "Chat"]
)
with tab_dash:
    dashboard_page.render_dashboard(
        df, scored, database.fetch_budgets(), income, low_confidence_rows, review_inflow_rows
    )
with tab_forecast:
    forecast_page.render_forecast(df)
with tab_anom:
    anomalies_page.render_anomalies(scored)
with tab_chat:
    chat.render_chat(get_agent(), income)

st.caption(
    "All processing happens locally on this machine. Educational demo with "
    "synthetic data - not audited for real financial decisions."
)
