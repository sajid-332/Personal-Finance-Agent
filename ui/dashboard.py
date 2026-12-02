"""Dashboard page: metric cards, donut chart, monthly trend and transactions."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import CATEGORIES, CURRENCY
from db import save_correction, update_transaction_category


def render_dashboard(
    df: pd.DataFrame,
    scored: pd.DataFrame,
    budgets: list[dict],
    income: float,
    low_confidence_rows: list[dict],
) -> None:
    """Render the overview: metrics, charts, budget bars and the tx table."""
    st.subheader("Dashboard")
    if df.empty:
        st.warning("No transactions in this period - upload a CSV or load the demo dataset.")
        return

    total = float(df["amount"].sum())
    months_active = max(1, df["date"].str[:7].nunique())
    spend_by_cat = df.groupby("category")["amount"].sum().sort_values(ascending=False)
    top_cat = spend_by_cat.index[0] if not spend_by_cat.empty else "-"
    suspicious = int(scored["is_anomaly"].sum()) if not scored.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total spent", f"{CURRENCY}{total:,.0f}")
    m2.metric("Monthly average", f"{CURRENCY}{total / months_active:,.0f}")
    m3.metric("Top category", top_cat, f"{CURRENCY}{spend_by_cat.iloc[0]:,.0f}")
    m4.metric("Suspicious charges", suspicious)

    left, right = st.columns([1, 1.4])
    with left:
        donut = px.pie(
            values=spend_by_cat.values,
            names=spend_by_cat.index,
            hole=0.45,
            color_discrete_sequence=px.colors.sequential.Emrld,
        )
        donut.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(donut, use_container_width=True)
    with right:
        monthly = df.assign(month=df["date"].str[:7]).groupby("month")["amount"].sum()
        trend = px.line(
            x=monthly.index,
            y=monthly.values,
            markers=True,
            labels={"x": "Month", "y": f"Spent ({CURRENCY})"},
        )
        trend.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(trend, use_container_width=True)

    _render_budget_bars(df, budgets)
    _render_transaction_editor(df)
    _render_low_confidence_review(low_confidence_rows)


def _render_budget_bars(df: pd.DataFrame, budgets: list[dict]) -> None:
    """Progress bar per budget against the latest month in the period."""
    st.markdown("#### Budget usage (latest month)")
    if not budgets:
        st.caption("No budgets yet - ask the chat agent, e.g. 'Set a monthly limit of 6000 for Food'.")
        return
    current_month = df["date"].max()[:7]
    for budget in budgets:
        mask = (df["category"] == budget["category"]) & (df["date"].str.startswith(current_month))
        spent = float(df[mask]["amount"].sum())
        limit = float(budget["monthly_limit"])
        ratio = min(1.0, spent / limit) if limit > 0 else 0.0
        st.write(f"**{budget['category']}** - {CURRENCY}{spent:,.0f} of {CURRENCY}{limit:,.0f}")
        st.progress(ratio)


def _render_transaction_editor(df: pd.DataFrame) -> None:
    """Editable category column; saved edits become corrections for retraining."""
    with st.expander("Transactions & corrections", expanded=False):
        view = df[["id", "date", "description", "amount", "category", "confidence"]].copy()
        view["category"] = view["category"].fillna("(uncategorized)")
        edited = st.data_editor(
            view,
            hide_index=True,
            use_container_width=True,
            column_config={
                "category": st.column_config.SelectboxColumn(
                    "Category", options=["(uncategorized)"] + CATEGORIES
                ),
                "confidence": st.column_config.NumberColumn("Confidence", disabled=True, format="%.2f"),
            },
        )
        if st.button("Save category corrections"):
            diff = edited[["id", "category"]].merge(
                view[["id", "category", "description", "date"]], on="id", suffixes=("", "_old")
            )
            changed = diff[
                (diff["category"] != diff["category_old"]) & (diff["category"] != "(uncategorized)")
            ]
            saved = 0
            for row in changed.itertuples():
                update_transaction_category(int(row.id), row.category, 1.0, 1)
                save_correction(row.description, row.category, row.date)
                saved += 1
            if saved:
                st.cache_data.clear()
            st.success(
                f"Saved {saved} correction(s) - they will be used at the next retrain."
                if saved
                else "No changes to save."
            )


def _render_low_confidence_review(rows: list[dict]) -> None:
    """Human-in-the-loop flow for predictions below the confidence threshold."""
    if not rows:
        return
    with st.expander(f"Needs your confirmation ({len(rows)})", expanded=True):
        st.caption(
            "The model is less than 70% sure about these. Confirming stores a correction "
            "the categorizer will learn from at the next retrain."
        )
        for row in rows:
            col_text, col_choice, col_button = st.columns([3, 2, 1])
            amount = float(row["amount"])
            col_text.write(f"{row['date']} - **{row['description']}** ({CURRENCY}{amount:,.0f})")
            guess = row["category"] if row["category"] in CATEGORIES else CATEGORIES[-1]
            choice = col_choice.selectbox(
                "Category",
                CATEGORIES,
                index=CATEGORIES.index(guess),
                key=f"cat-{row['id']}",
                label_visibility="collapsed",
            )
            if col_button.button("Confirm", key=f"ok-{row['id']}"):
                update_transaction_category(int(row["id"]), choice, 1.0, 1)
                save_correction(row["description"], choice, row["date"])
                st.cache_data.clear()
                st.rerun()
