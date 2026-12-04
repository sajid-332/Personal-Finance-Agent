"""Forecast page: actual vs predicted spend and model comparison."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CATEGORIES, CURRENCY
from ml import forecaster

WIDTH = "stretch"  # replaces the deprecated use_container_width=True


@st.cache_data(show_spinner=False)
def _forecast_for(df: pd.DataFrame, category: str | None) -> dict:
    return forecaster.forecast_next_month(forecaster.monthly_series(df, category))


@st.cache_data(show_spinner=False)
def _comparison_for(df: pd.DataFrame, category: str | None) -> dict:
    return forecaster.compare_forecasters(forecaster.monthly_series(df, category))


@st.cache_data(show_spinner=False)
def _category_forecasts(df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for cat in sorted(df["category"].dropna().unique()):
        series = forecaster.monthly_series(df, cat)
        if len(series) >= 4:
            result = forecaster.forecast_next_month(series)
            rows.append({"category": cat, "forecast": round(result["point"], 2)})
    return sorted(rows, key=lambda r: -r["forecast"])


def render_forecast(df: pd.DataFrame) -> None:
    """Actual history line + next-month forecast point with an error bar."""
    st.subheader("Spending Forecast")
    if df.empty:
        st.warning("No transactions yet.")
        return

    choice = st.selectbox("Category", ["All categories"] + CATEGORIES)
    category = None if choice == "All categories" else choice
    series = forecaster.monthly_series(df, category)
    if len(series) < 4:
        st.info("At least 4 months of history are needed for a forecast.")
        return

    result = _forecast_for(df, category)
    comparison = _comparison_for(df, category)
    point, low, high = result["point"], result["low"], result["high"]
    next_ts = (series.index[-1] + 1).to_timestamp()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index.to_timestamp(),
            y=series.values,
            mode="lines+markers",
            name="Actual",
            line=dict(color="#2A9D8F"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[next_ts],
            y=[point],
            mode="markers",
            name="Next month",
            marker=dict(color="#E76F51", size=13),
            error_y=dict(
                type="data", array=[max(0.0, high - point)], arrayminus=[max(0.0, point - low)],
                visible=True,
            ),
        )
    )
    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10),
        yaxis_title=f"Spent ({CURRENCY})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, width=WIDTH)

    c1, c2, c3 = st.columns(3)
    c1.metric("Forecast", f"{CURRENCY}{point:,.0f}")
    c2.metric("80% range", f"{CURRENCY}{low:,.0f} - {CURRENCY}{high:,.0f}")
    chosen = comparison.get(result["model"], {})
    c3.metric(
        "Model",
        result["model"],
        f"MAPE {chosen['mape']}%" if chosen.get("mape") is not None else None,
    )

    metrics = result.get("metrics", {})
    if metrics.get("note"):
        st.caption(f"Reliability note: {metrics['note']}.")
    if comparison.get("baseline_beats_model"):
        st.caption(
            "The naive 'repeat last month' baseline scored as well as or better than the "
            "model on this series - treat the forecast with extra caution."
        )

    st.markdown("#### Model comparison (walk-forward validation)")
    table = pd.DataFrame({k: v for k, v in comparison.items() if k not in {"best", "baseline_beats_model"}}).T
    table["chosen"] = [k == comparison.get("best") for k in table.index]
    st.dataframe(table, width=WIDTH)
    st.caption(
        "The model row named 'sklearn-gbr' means xgboost is not installed and sklearn's "
        "GradientBoosting is used - it is never reported as 'XGBoost'."
    )

    st.markdown("#### Next month by category")
    rows = _category_forecasts(df)
    if rows:
        bar_df = pd.DataFrame(rows).set_index("category")
        st.bar_chart(bar_df["forecast"])
        st.caption("Numbers come from the same forecaster - the agent never invents them.")
    else:
        st.caption("Not enough per-category history yet.")
