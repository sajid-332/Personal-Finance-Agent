"""Pure pandas helpers for amounts, periods and sign conventions.

Sign convention (see ``config.py``):

* ``amount > 0``  -> money out (expense)
* ``amount < 0``  -> money in (salary credit or a refund of a purchase)

Money-in rows carry an explicit ``transaction_type`` ('income' or 'refund')
where the data supports it; older frames without that column fall back to a
category heuristic. Every total in the app is labelled with the period it
covers so a multi-month total is never silently compared with a
single-month number.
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


def _income_mask(df: pd.DataFrame) -> pd.Series:
    """True for money-in rows that are salary-like income, not refunds.

    Uses the explicit ``transaction_type`` column when the frame carries one;
    otherwise a labelled ``Income`` category decides, and rows without a
    type or label (ambiguous money-in) are treated as income only when their
    description matches no merchant seen in spending.
    """
    inflow = inflow_rows(df)
    if inflow.empty:
        return pd.Series(dtype=bool)  # empty mask; consumers handle it

    has_type = "transaction_type" in inflow.columns and inflow["transaction_type"].notna().any()
    if has_type:
        # explicit types: income rows are income, refund rows are not
        return inflow["transaction_type"] == "income"

    category = inflow.get("category")
    if category is not None:
        is_income = (category == INCOME_CATEGORY).fillna(False)
    else:
        is_income = pd.Series(False, index=inflow.index)
    # unlabelled money-in is only income when it does not reference a merchant
    # seen in spending (that would make it a refund of that purchase)
    unlabelled = category.isna() if category is not None else pd.Series(True, index=inflow.index)
    if unlabelled.any():
        merchants = set(expense_rows(df)["description"].astype(str))
        looks_like_refund = inflow[unlabelled]["description"].astype(str).isin(merchants)
        is_income.loc[unlabelled] = ~looks_like_refund.values
    return is_income


def total_spent(df: pd.DataFrame) -> float:
    """Gross spending (positive amounts) over the frame's period."""
    expenses = expense_rows(df)
    return float(expenses["amount"].sum()) if not expenses.empty else 0.0


def total_inflow(df: pd.DataFrame) -> float:
    """Positive magnitude of all money-in rows (income + refunds)."""
    inflow = inflow_rows(df)
    return float(-inflow["amount"].sum()) if not inflow.empty else 0.0


def income_total(df: pd.DataFrame) -> float:
    """Money-in that is salary-like income (never a refund of a purchase)."""
    inflow = inflow_rows(df)
    if inflow.empty:
        return 0.0
    return float(-inflow[_income_mask(df)]["amount"].sum())


def refund_total(df: pd.DataFrame) -> float:
    """Money-in that is a refund of a purchase, not salary-like income.

    Uses the explicit ``transaction_type`` where available; otherwise the
    complement of :func:`income_total` under the category heuristic.
    """
    inflow = inflow_rows(df)
    if inflow.empty:
        return 0.0
    return float(-inflow[~_income_mask(df)]["amount"].sum())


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


def monthly_income_series(df: pd.DataFrame) -> pd.Series:
    """Salary-like money-in per calendar month (income only, indexed 'YYYY-MM')."""
    inflow = inflow_rows(df)
    if inflow.empty or "date" not in inflow.columns:
        return pd.Series(dtype=float)
    income = inflow[_income_mask(df).fillna(False)]
    if income.empty:
        return pd.Series(dtype=float)
    monthly = income.assign(month=income["date"].astype(str).str[:7])
    return (-monthly.groupby("month")["amount"].sum()).sort_index()


def monthly_refund_series(df: pd.DataFrame) -> pd.Series:
    """Refund money-in per calendar month (indexed 'YYYY-MM')."""
    inflow = inflow_rows(df)
    if inflow.empty or "date" not in inflow.columns:
        return pd.Series(dtype=float)
    refunds = inflow[~_income_mask(df).fillna(False)]
    if refunds.empty:
        return pd.Series(dtype=float)
    monthly = refunds.assign(month=refunds["date"].astype(str).str[:7])
    return (-monthly.groupby("month")["amount"].sum()).sort_index()
