"""Anomaly detection: Isolation Forest, z-score baseline and duplicate checks.

Each *expense* transaction (``amount > 0``) gets:

* an Isolation Forest decision over engineered features,
* a per-category z-score of its amount,
* a duplicate flag when the same merchant + amount repeats within 24 hours,

and a combined human-readable ``reason`` string for the UI. Money-in rows
(salary credits, refunds) are never flagged: they are regular events, and
scanning them would raise a false alarm on every pay day.

An anomaly flag is a *review signal*, not proof of fraud - the UI and the
agent say so explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import ANOMALY_CONTAMINATION, DUPLICATE_WINDOW_HOURS, ZSCORE_THRESHOLD

FEATURES = ["amount", "amount_z", "day_of_week", "merchant_freq"]


def add_stat_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach amount z-score (within category), weekday and merchant frequency."""
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    cat_mean = frame.groupby("category")["amount"].transform("mean")
    cat_std = frame.groupby("category")["amount"].transform("std").replace(0, np.nan)
    frame["amount_z"] = ((frame["amount"] - cat_mean) / cat_std).fillna(0.0)
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["merchant_freq"] = frame.groupby("description")["description"].transform("count")
    return frame


class AnomalyDetector:
    """Isolation Forest over the engineered feature block."""

    def __init__(self, contamination: float = ANOMALY_CONTAMINATION) -> None:
        self.model = IsolationForest(contamination=contamination, random_state=42)

    def fit_predict_features(self, df: pd.DataFrame) -> np.ndarray:
        """Return +1 for inliers and -1 for outliers (sklearn convention)."""
        frame = add_stat_features(df)
        X = frame[FEATURES].to_numpy()
        return self.model.fit_predict(X)


def find_duplicates(
    df: pd.DataFrame, window_hours: int = DUPLICATE_WINDOW_HOURS
) -> pd.Series:
    """Boolean mask (aligned to ``df``) marking later copies of a charge.

    A row is a duplicate when an earlier row with the same description and
    amount happened within ``window_hours``.
    """
    frame = df.copy()
    frame["_dt"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("_dt")
    gap = frame.groupby(["description", "amount"])["_dt"].diff()
    mask = gap.notna() & (gap <= pd.Timedelta(hours=window_hours))
    return mask.reindex(df.index).fillna(False)


def flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Return the frame with ``is_anomaly``, ``reason`` and intermediate flags.

    Only expense rows (``amount > 0``) are scored; money-in rows keep
    ``is_anomaly = False`` with an explanatory reason. The returned frame is
    a copy aligned 1:1 with the input rows (same order).
    """
    out = df.copy().reset_index(drop=True)
    original_dates = out["date"]
    if df.empty:
        out["is_anomaly"] = pd.Series(dtype=bool)
        out["reason"] = pd.Series(dtype=object)
        return out

    expense_mask = (out["amount"] > 0).to_numpy()
    out["is_anomaly"] = False
    out["reason"] = ""
    out.loc[~expense_mask, "reason"] = "money-in rows are not scanned for anomalies"

    if expense_mask.any():
        frame = add_stat_features(out.loc[expense_mask].copy())
        frame["iforest_outlier"] = AnomalyDetector().fit_predict_features(frame) == -1
        frame["z_outlier"] = frame["amount_z"].abs() > ZSCORE_THRESHOLD
        frame["is_duplicate"] = find_duplicates(frame, DUPLICATE_WINDOW_HOURS)

        reasons: list[str] = []
        for row in frame.itertuples():
            parts: list[str] = []
            if row.iforest_outlier:
                parts.append("Isolation Forest outlier")
            if row.z_outlier:
                label = (
                    row.category if isinstance(row.category, str) and row.category else "category"
                )
                parts.append(f"Amount {row.amount_z:.1f} sigma above {label} average")
            if row.is_duplicate:
                parts.append("Duplicate charge within 24h")
            reasons.append("; ".join(parts))

        out.loc[expense_mask, "reason"] = reasons
        out.loc[expense_mask, "is_anomaly"] = frame[
            ["iforest_outlier", "z_outlier", "is_duplicate"]
        ].any(axis=1).to_numpy()

    out["is_anomaly"] = out["is_anomaly"].astype(bool)
    out["date"] = original_dates.to_numpy()  # keep the original date strings
    return out


def drop_flagged(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove anomaly-flagged rows so forecasts see the regular pattern.

    This is the single anomaly filter used by production forecasts and by
    the offline evaluation, so both always apply identical rules.
    """
    if frame.empty:
        return frame
    scored = flag_anomalies(frame)
    return frame[~scored["is_anomaly"].to_numpy()]
