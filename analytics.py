"""Pure pandas helpers for amounts, periods and sign conventions.

Sign convention (see ``config.py``):

* ``amount > 0``  -> money out (expense)
* ``amount < 0``  -> money in (salary credit or a refund of a purchase)

Every total in the app is labelled with the period it covers so a
multi-month total is never silently compared with a single-month number.
"""
from __future__ import annotations

import pandas as pd

from config import INCOME_CATEGORY


def expense_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Only money-out rows (the analytics that follow are expense-only)."""
    if df.empty or "amount" not in df.columns:
        return df.iloc[0:0]
    return df[df["amount"] > 0]


def inflow_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Only money-in rows (salary credits and refunds)."""
    if df.empty or "amount" not in df.columns:
        return df.iloc[0:0]
    return df[df["amount"] < 0]


def total_spent(df: pd.DataFrame) -> float:
    """Gross spending (positive amounts) over the frame's period."""
    expenses = expense_rows(df)
    return float(expenses["amount"].sum()) if not expenses.empty else 0.0


def total_inflow(df: pd.DataFrame) -> float:
    """Positive magnitude of all money-in rows (income + refunds)."""
    inflow = inflow_rows(df)
    return float(-inflow["amount"].sum()) if not inflow.empty else 0.0


def refund_total(df: pd.DataFrame) -> float:
    """Money-in rows that are refunds rather than salary-like income.

    A money-in row counts as a refund when its category is an expense
    category (or missing) and it is not labelled ``Income``. Rows without a
    category count as refunds only when their description references a
    merchant seen in spending.
    """
    inflow = inflow_rows(df)
    if inflow.empty:
        return 0.0
    category = inflow.get("category")
    if category is None:
        is_refund = inflow["description"].astype(str).isin(
            set(expense_rows(df)["description"].astype(str))
        )
    else:
        is_refund = (category != INCOME_CATEGORY).fillna(True)
        unlabelled = category.isna()
        if unlabelled.any():
            merchants = set(expense_rows(df)["description"].astype(str))
            is_refund[unlabelled] = inflow[unlabelled]["description"].astype(str).isin(merchants)
    return float(-inflow[is_refund.fillna(False)]["amount"].sum())


def months_in_period(df: pd.DataFrame) -> int:
    """Number of distinct calendar months covered by the frame (min 1)."""
    if df.empty or "date" not in df.columns:
        return 1
    return max(1, int(df["date"].astype(str).str[:7].nunique()))


def period_label(df: pd.DataFrame) -> str:
    """Human-readable label of the frame's date range, e.g. 2025-06-01 .. 2025-11-30."""
    if df.empty or "date" not in df.columns:
        return "no data"
    dates = df["date"].astype(str).sort_values()
    return f"{dates.iloc[0][:10]} to {dates.iloc[-1][:10]}"


def monthly_average_spent(df: pd.DataFrame) -> float:
    """Gross spending divided by the months the period actually spans."""
    return total_spent(df) / months_in_period(df)


def monthly_spend_series(df: pd.DataFrame) -> pd.Series:
    """Gross spending per calendar month (expenses only, indexed 'YYYY-MM')."""
    expenses = expense_rows(df)
    if expenses.empty or "date" not in expenses.columns:
        return pd.Series(dtype=float)
    monthly = expenses.assign(month=expenses["date"].astype(str).str[:7])
    return monthly.groupby("month")["amount"].sum().sort_index()


def monthly_inflow_series(df: pd.DataFrame) -> pd.Series:
    """Money-in magnitude per calendar month (indexed 'YYYY-MM')."""
    inflow = inflow_rows(df)
    if inflow.empty or "date" not in inflow.columns:
        return pd.Series(dtype=float)
    monthly = inflow.assign(month=inflow["date"].astype(str).str[:7])
    return (-monthly.groupby("month")["amount"].sum()).sort_index()
