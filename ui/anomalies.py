"""Anomalies page: scatter plot, reason table and review controls."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

WIDTH = "stretch"  # replaces the deprecated use_container_width=True


def render_anomalies(scored: pd.DataFrame) -> None:
    """Red dots = flagged transactions; blue-grey dots = normal."""
    st.subheader("Anomaly Detection")
    if scored.empty:
        st.warning("No transactions yet.")
        return

    anomalies = scored[scored["is_anomaly"]].copy()
    reviewed: list = st.multiselect(
        "Reviewed (hidden from the chart)",
        options=anomalies["id"].tolist() if "id" in anomalies else [],
        default=[],
    )
    if reviewed and "id" in scored:
        shown = scored[~scored["id"].isin(reviewed)]
        anomalies = anomalies[~anomalies["id"].isin(reviewed)]
    else:
        shown = scored

    st.metric("Suspicious transactions", len(anomalies))
    st.caption(
        "A flag is a **review signal, not proof of fraud**. Duplicate-charge flags repeat "
        "the same merchant + amount within 24h - two legitimate purchases can look "
        "identical, so check each one before acting. Re-importing the same statement "
        "never creates new duplicate alerts (imports are idempotent)."
    )

    plot_df = shown.copy()
    plot_df["date"] = pd.to_datetime(plot_df["date"])
    plot_df["status"] = plot_df["is_anomaly"].map({True: "Anomaly", False: "Normal"})
    log_scale = st.checkbox("Log scale amounts", value=True)
    fig = px.scatter(
        plot_df,
        x="date",
        y="amount",
        color="status",
        hover_data={"description": True, "category": True, "date": True, "status": False},
        color_discrete_map={"Normal": "#264653", "Anomaly": "#E63946"},
        log_y=log_scale,
        labels={"amount": "Amount", "date": "Date"},
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
    st.plotly_chart(fig, width=WIDTH)

    st.markdown("#### Why they were flagged")
    if anomalies.empty:
        st.success("Nothing suspicious in this period.")
    else:
        table = anomalies[["date", "description", "amount", "category", "reason"]].sort_values(
            "amount", ascending=False
        )
        st.dataframe(table, width=WIDTH, hide_index=True)
