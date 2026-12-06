"""Dashboard page: metric cards, donut chart, monthly trend and transactions.

All totals carry an explicit period label (Fix 5): a multi-month total is
never presented next to a one-month number without saying so. Money-in rows
(negative amounts) are split into salary-like **income** and **refunds** -
separate from gross spend, using the stored ``transaction_type`` with the
category heuristic as fallback.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import analytics
from config import CATEGORIES, CURRENCY, INCOME_CATEGORY, REVIEW_CATEGORIES
from db import save_correction, update_transaction_category

WIDTH = "stretch"  # replaces the deprecated use_container_width=True


def render_dashboard(
    df: pd.DataFrame,
    scored: pd.DataFrame,
    budgets: list[dict],
    income: float,
    low_confidence_rows: list[dict],
    review_inflow_rows: list[dict] | None = None,
) -> None:
    """Render the overview: metrics, charts, budget bars and the tx table."""
    st.subheader("Dashboard")
    if df.empty:
        st.warning("No transactions in this period - upload a CSV or load the demo dataset.")
        return

    period = analytics.period_label(df)
    months = analytics.months_in_period(df)
    spent = analytics.total_spent(df)
    income_in = analytics.income_total(df)
    refunds = analytics.refund_total(df)
    net = income_in + refunds - spent

    spend_by_cat = (
        analytics.expense_rows(df)[
            analytics.expense_rows(df)["category"].fillna("__none__") != INCOME_CATEGORY
        ]
        .groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
    )
    top_cat = spend_by_cat.index[0] if not spend_by_cat.empty else None
    suspicious = int(scored["is_anomaly"].sum()) if not scored.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Total spent ({period})", f"{CURRENCY}{spent:,.0f}")
    m2.metric(f"Monthly average (over {months} months)", f"{CURRENCY}{analytics.monthly_average_spent(df):,.0f}")
    if top_cat is not None:
        m3.metric("Top expense category", top_cat, f"{CURRENCY}{spend_by_cat.iloc[0]:,.0f}")
    else:
        m3.metric("Top expense category", "-", "no expenses in this period")
    m4.metric("Suspicious charges", suspicious)

    c1, c2 = st.columns(2)
    c1.metric(f"Income received ({period})", f"{CURRENCY}{income_in:,.0f}")
    c2.metric(f"Refunds received ({period})", f"{CURRENCY}{refunds:,.0f}")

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
        monthly_income = analytics.monthly_income_series(df)
        monthly_refunds = analytics.monthly_refund_series(df)
        trend_df = pd.DataFrame(
            {
                "Spent": monthly_spend,
                "Income": monthly_income.reindex(monthly_spend.index).fillna(0.0),
                "Refunds": monthly_refunds.reindex(monthly_spend.index).fillna(0.0),
            }
        )
        trend = px.line(
            trend_df,
            x=trend_df.index,
            y=["Spent", "Income", "Refunds"],
            markers=True,
            labels={"x": "Month", "value": f"Amount ({CURRENCY})", "variable": ""},
        )
        trend.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(trend, width=WIDTH)

    st.caption(
        "Spending totals are gross expenses (amount > 0); salary credits and refunds "
        "(amount < 0) are counted separately from spending and from each other, and are "
        "excluded from forecasts."
    )

    _render_budget_bars(df, budgets)
    _render_transaction_editor(df)
    _render_low_confidence_review(low_confidence_rows)
    _render_inflow_review(review_inflow_rows or [])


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


def _confidence_label(confidence: float | None, source: str | None, is_confirmed: int) -> str:
    """One cell of the Confidence column - the score AND where it came from.

    A model prediction shows its calibrated score; a rule-selected category
    (salary -> Income), a CSV-supplied label and a user-confirmed label are
    explicitly *not* model scores and must never be displayed as one.
    """
    if is_confirmed:
        return "Confirmed by you"
    if source == "model":
        if confidence is None:
            return "Model - not scored"
        return f"Model {confidence:.0%}"
    if source == "rule":
        return "Rule - not model-scored"
    if source == "csv":
        return "CSV label - not model-scored"
    if source == "user":
        return "Confirmed by you"
    # older rows without a recorded source
    if confidence is None:
        return "Not scored"
    return f"{confidence:.0%}"


def _render_transaction_editor(df: pd.DataFrame) -> None:
    """Editable category column; saved edits become corrections for retraining."""
    with st.expander("Transactions & corrections", expanded=False):
        st.caption(
            "Confidence shows the model's calibrated score only for its own "
            "predictions. Rule-selected categories (salary -> Income), labels "
            "supplied by your CSV and your confirmations are marked as such - "
            "they are not model-scored."
        )
        columns = ["id", "date", "description", "amount", "category", "confidence"]
        if "category_source" in df.columns:
            columns.append("category_source")
        view = df.reindex(columns=columns).copy()
        view["category"] = view["category"].fillna("(uncategorized)")
        # Confidence column: the score plus its source, so a model prediction
        # is never confused with a CSV label, a keyword rule or your own
        # confirmation ('None' is never shown raw).
        if "is_confirmed" not in view.columns:
            view["is_confirmed"] = 0
        source_col = view["category_source"] if "category_source" in view.columns else None
        view["confidence"] = [
            _confidence_label(c, s, k)
            for c, s, k in zip(
                view["confidence"],
                source_col if source_col is not None else [None] * len(view),
                view["is_confirmed"],
            )
        ]
        if "category_source" in view.columns:
            view = view.drop(columns=["category_source"])
        edited = st.data_editor(
            view,
            width=WIDTH,
            hide_index=True,
            column_config={
                "category": st.column_config.SelectboxColumn(
                    "Category", options=["(uncategorized)"] + REVIEW_CATEGORIES
                ),
                "confidence": st.column_config.TextColumn("Confidence", disabled=True),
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
                update_transaction_category(int(row.id), row.category, 1.0, 1, source="user")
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
            "the categorizer will learn from at the next retrain. Income rows can be "
            "confirmed as Income - it is a valid transaction label."
        )
        for row in rows:
            col_text, col_choice, col_button = st.columns([3, 2, 1])
            amount = float(row["amount"])
            col_text.write(f"{row['date']} - **{row['description']}** ({CURRENCY}{amount:,.0f})")
            guess = row["category"] if row["category"] in REVIEW_CATEGORIES else CATEGORIES[-1]
            choice = col_choice.selectbox(
                "Category",
                REVIEW_CATEGORIES,
                index=REVIEW_CATEGORIES.index(guess),
                key=f"cat-{row['id']}",
                label_visibility="collapsed",
            )
            if col_button.button("Confirm", key=f"ok-{row['id']}"):
                update_transaction_category(int(row["id"]), choice, 1.0, 1, source="user")
                save_correction(row.description, choice, row["date"], transaction_id=int(row["id"]))
                st.cache_data.clear()
                st.rerun()


def _render_inflow_review(rows: list[dict]) -> None:
    """Money-in rows that are neither salary-like nor refund-like.

    The categorizer never guesses these - they are classified as income or a
    refund only when the user picks one here, keeping every automatic money-in
    label reviewable.
    """
    if not rows:
        return
    with st.expander(f"Money-in rows needing your review ({len(rows)})", expanded=True):
        st.caption(
            "These money-in rows mention neither salary nor a refund, so they were "
            "not classified automatically. Mark them as Income or as a refund of one "
            "of your expense categories - or leave them unlabelled."
        )
        for row in rows:
            col_text, col_choice, col_income, col_refund = st.columns([3, 1.4, 1, 1])
            amount = float(row["amount"])
            col_text.write(f"{row['date']} - **{row['description']}** ({CURRENCY}{-amount:,.0f} in)")
            if col_income.button("Income", key=f"in-{row['id']}"):
                update_transaction_category(int(row["id"]), INCOME_CATEGORY, 1.0, 1)
                save_correction(row["description"], INCOME_CATEGORY, row["date"], transaction_id=int(row["id"]))
                st.cache_data.clear()
                st.rerun()
            if col_refund.button("Refund", key=f"rf-{row['id']}"):
                # refund of a purchase: the model guesses the merchant's category
                from tools import finance_tools

                category, _confidence = finance_tools._get_model().predict_one(row["description"])
                update_transaction_category(int(row["id"]), category, 1.0, 1)
                save_correction(row["description"], category, row["date"], transaction_id=int(row["id"]))
                st.cache_data.clear()
                st.rerun()
