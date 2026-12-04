"""Dashboard page: metric cards, donut chart, monthly trend and transactions.

All totals carry an explicit period label (Fix 5): a multi-month total is
never presented next to a one-month number without saying so. Money-in rows
(negative amounts) are shown as income/refunds, separate from gross spend.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import analytics
from config import CATEGORIES, CURRENCY
from db import save_correction, update_transaction_category

WIDTH = "stretch"  # replaces the deprecated use_container_width=True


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

    period = analytics.period_label(df)
    months = analytics.months_in_period(df)
    spent = analytics.total_spent(df)
    inflow = analytics.total_inflow(df)
    refunds = analytics.refund_total(df)
    net = inflow - spent

    spend_by_cat = (
        analytics.expense_rows(df).groupby("category")["amount"].sum().sort_values(ascending=False)
    )
    top_cat = spend_by_cat.index[0] if not spend_by_cat.empty else "-"
    suspicious = int(scored["is_anomaly"].sum()) if not scored.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Total spent ({period})", f"{CURRENCY}{spent:,.0f}")
    m2.metric(f"Monthly average (over {months} months)", f"{CURRENCY}{analytics.monthly_average_spent(df):,.0f}")
    m3.metric("Top expense category", top_cat, f"{CURRENCY}{spend_by_cat.iloc[0]:,.0f}")
    m4.metric("Suspicious charges", suspicious)

    c1, c2 = st.columns(2)
    c1.metric(
        f"Income & refunds received ({period})",
        f"{CURRENCY}{inflow:,.0f}",
        f"incl. {CURRENCY}{refunds:,.0f} refunds",
    )
    c2.metric(f"Net over the period ({period})", f"{CURRENCY}{net:,.0f}")

    left, right = st.columns([1, 1.4])
    with left:
        if not spend_by_cat.empty:
            donut = px.pie(
                values=spend_by_cat.values,
                names=spend_by_cat.index,
                hole=0.45,
                color_discrete_sequence=px.colors.sequential.Emrld,
            )
            donut.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
            st.plotly_chart(donut, width=WIDTH)
        else:
            st.info("No expense rows in this period.")
    with right:
        monthly_spend = analytics.monthly_spend_series(df)
        monthly_in = analytics.monthly_inflow_series(df)
        trend_df = pd.DataFrame(
            {
                "Spent": monthly_spend,
                "Income & refunds": monthly_in.reindex(monthly_spend.index).fillna(0.0),
            }
        )
        trend = px.line(
            trend_df,
            x=trend_df.index,
            y=["Spent", "Income & refunds"],
            markers=True,
            labels={"x": "Month", "value": f"Amount ({CURRENCY})", "variable": ""},
        )
        trend.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(trend, width=WIDTH)

    st.caption(
        "Spending totals are gross expenses (amount > 0); salary credits and refunds "
        "(amount < 0) are shown separately and are excluded from forecasts."
    )

    _render_budget_bars(df, budgets)
    _render_transaction_editor(df)
    _render_low_confidence_review(low_confidence_rows)


def _render_budget_bars(df: pd.DataFrame, budgets: list[dict]) -> None:
    """Progress bar per budget against the latest month in the period."""
    st.markdown("#### Budget usage (latest month in the period only)")
    if not budgets:
        st.caption("No budgets yet - ask the chat agent, e.g. 'Set a monthly limit of 6000 for Food'.")
        return
    current_month = df["date"].max()[:7]
    for budget in budgets:
        mask = (df["category"] == budget["category"]) & (df["date"].str.startswith(current_month))
        spent = float(df[mask]["amount"].clip(lower=0).sum())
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
            width=WIDTH,
            hide_index=True,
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
                save_correction(row.description, row.category, row.date, transaction_id=int(row.id))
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
                save_correction(row["description"], choice, row["date"], transaction_id=int(row["id"]))
                st.cache_data.clear()
                st.rerun()
