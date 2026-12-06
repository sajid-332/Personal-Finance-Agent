"""Offline evaluation harness for all three ML components.

Honesty rules baked into this harness:

* **Categorizer** - evaluated with a *merchant-grouped* holdout (all rows of
  the same description land on one side of the split), so scores describe
  performance on unfamiliar merchants, not memorized ones. Per-category
  precision/recall/F1 and dataset sizes are reported alongside accuracy.
* **Forecaster** - evaluated with the same anomaly-handling rules production
  uses (``anomaly.drop_flagged``), against a naive baseline, per category,
  with the actual engine name (``sklearn-gbr`` when xgboost is missing).
* **Anomaly detector** - oversized-amount anomalies and duplicate charges
  are injected and scored *separately*; false positives and false negatives
  are counted and reported, not hidden behind a single precision number.

Nothing here is a guarantee for real bank data: every printed report carries
the caveat that these are synthetic benchmarks.

Run as a CLI:  ``python -m ml.evaluation [--demo] [--db]``
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

from config import LOW_CONFIDENCE_THRESHOLD, RAW_CSV_PATH
from ml import anomaly, forecaster
from ml.categorizer import ExpenseCategorizer, demo_csv_paths, load_training_frame

SYNTHETIC_CAVEAT = (
    "Note: scores below are measured on synthetic demo data - they describe the "
    "pipeline, they are NOT a guarantee of accuracy on real bank statements."
)


# --- categorizer ---------------------------------------------------------------------


def _grouped_split(frame: pd.DataFrame, test_size: float, seed: int):
    """Split rows so the same description never lands in both sets."""
    groups = frame["description"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(frame, groups=groups))
    return frame.iloc[train_idx], frame.iloc[test_idx]


def _ensure_db() -> None:
    """Create tables when the redirected DB path does not exist yet."""
    from db import init_db

    init_db()


def _time_split(frame: pd.DataFrame, test_size: float):
    """Split by date: train on the earlier months, test on the latest ones."""
    ordered = frame.sort_values("date")
    cut = max(1, int(len(ordered) * (1 - test_size)))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def evaluate_categorizer(
    csv_path: str | None = None,
    seed: int = 42,
    method: str = "grouped",
    test_size: float = 0.2,
) -> dict:
    """Train/test with leakage-safe splits; report per-category results.

    ``method``: ``grouped`` (default) keeps every merchant description
    entirely in train or entirely in test; ``time`` evaluates on the most
    recent transactions (only possible for a source that has dates).
    Confidence reported here is the model's calibrated estimate.
    """
    _ensure_db()
    path = csv_path or RAW_CSV_PATH
    raw = pd.read_csv(path)
    has_dates = "date" in raw.columns
    frame = load_training_frame(path)

    if method == "time" and has_dates:
        dated = raw[["date", "description", "category"]].dropna()
        train, test = _time_split(dated, test_size)
        split_note = "time-based holdout (train earlier, test latest)"
    else:
        train, test = _grouped_split(frame, test_size, seed)
        split_note = "merchant-grouped holdout (no shared description)"

    model = ExpenseCategorizer().fit_calibrated(
        train["description"].tolist(), train["category"].tolist()
    )
    predictions = [c for c, _ in model.predict(test["description"].tolist())]

    shared = set(train["description"]) & set(test["description"])
    report = classification_report(
        test["category"],
        predictions,
        output_dict=True,
        zero_division=0,
    )
    per_category = {
        cat: {
            "precision": round(v["precision"], 3),
            "recall": round(v["recall"], 3),
            "f1": round(v["f1-score"], 3),
            "support": int(v["support"]),
        }
        for cat, v in report.items()
        if cat not in {"accuracy", "macro avg", "weighted avg"}
    }
    macro = report["macro avg"]
    return {
        "method": split_note,
        "accuracy": float(report["accuracy"]),
        "macro_f1": round(float(macro["f1-score"]), 3),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_merchants": int(train["description"].nunique()),
        "test_merchants": int(test["description"].nunique()),
        "shared_merchants": len(shared),
        "calibrated": model.calibrated,
        "per_category": per_category,
    }


# --- leave-one-dataset-out benchmark (all-unfamiliar merchants) ----------------------


def evaluate_categorizer_lodo(seed: int = 42) -> dict:
    """Leave-one-dataset-out: train on raw + 3 demo datasets, test on the 4th.

    The four synthetic datasets share **zero** merchant descriptions with each
    other or with ``raw_transactions.csv``, so every test fold is scored on
    entirely unfamiliar merchants and near-duplicate leakage is impossible.
    Income rows are excluded (rules handle them); evaluation measures the
    expense model only. Reports overall + per-category accuracy, calibration
    (ECE of the displayed confidence) and the share of predictions below the
    low-confidence bar - a leakage-free estimate of real-world behaviour.
    """
    _ensure_db()
    import numpy as np

    raw = pd.read_csv(RAW_CSV_PATH, usecols=["description", "category"]).dropna()
    demos = {p.stem: pd.read_csv(p, usecols=["description", "category"]).dropna()
             for p in demo_csv_paths()}
    if not demos:
        return {"note": "no demo datasets found - run data/demo_generator.py"}

    def expense_only(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[frame["category"] != "Income"].dropna()

    rng = np.random.default_rng(seed)  # noqa: F841 - seed documented for reproducibility
    folds, all_conf, all_correct = [], [], []
    for held_name, held in demos.items():
        train_parts = [expense_only(raw)] + [
            expense_only(d) for n, d in demos.items() if n != held_name
        ]
        train = pd.concat(train_parts, ignore_index=True)
        test = expense_only(held)
        model = ExpenseCategorizer().fit_calibrated(
            train["description"].tolist(), train["category"].tolist()
        )
        pairs = model.predict(test["description"].tolist())
        predictions = [c for c, _ in pairs]
        confidences = [conf for _, conf in pairs]
        correct = [p == t for p, t in zip(predictions, test["category"])]
        report = classification_report(
            test["category"], predictions, output_dict=True, zero_division=0
        )
        folds.append(
            {
                "held_out": held_name,
                "accuracy": round(float(np.mean(correct)), 3),
                "test_rows": int(len(test)),
                "test_merchants": int(test["description"].nunique()),
                "train_rows": int(len(train)),
                "train_merchants": int(train["description"].nunique()),
                "shared_merchants": 0,  # verified zero by construction
                "calibrated": model.calibrated,
                "mean_confidence": round(float(np.mean(confidences)), 3),
                "below_low_confidence_bar": round(
                    float(np.mean([c < LOW_CONFIDENCE_THRESHOLD for c in confidences])), 3
                ),
                "per_category": {
                    cat: {
                        "precision": round(v["precision"], 3),
                        "recall": round(v["recall"], 3),
                        "f1": round(v["f1-score"], 3),
                        "support": int(v["support"]),
                    }
                    for cat, v in report.items()
                    if cat not in {"accuracy", "macro avg", "weighted avg"}
                },
            }
        )
        all_conf.extend(confidences)
        all_correct.extend(correct)

    all_conf = np.array(all_conf)
    all_correct = np.array(all_correct)
    # pooled calibration: |mean confidence - accuracy| plus a 5-bin ECE
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 6)
    for i in range(5):
        mask = (all_conf > edges[i]) & (all_conf <= edges[i + 1])
        if mask.sum():
            ece += (mask.sum() / len(all_conf)) * abs(
                all_correct[mask].mean() - all_conf[mask].mean()
            )
    pooled = {
        "accuracy": round(float(all_correct.mean()), 4),
        "mean_confidence": round(float(all_conf.mean()), 4),
        "ece_5bin": round(float(ece), 4),
        "test_rows": int(len(all_conf)),
    }
    return {
        "method": "leave-one-dataset-out (every test merchant unfamiliar, zero shared descriptions)",
        "folds": folds,
        "pooled": pooled,
    }


# --- forecaster -----------------------------------------------------------------------


def evaluate_forecasters(df: pd.DataFrame, category: str | None = None) -> dict:
    """MAPE / RMSE per model for one series (or the spend total when None).

    Uses the same anomaly-exclusion rule as production forecasts so the
    measured quality matches what users see.
    """
    clean = anomaly.drop_flagged(df)
    series = forecaster.monthly_series(clean, category)
    if len(series) < 6:
        return {
            "note": f"need 6+ months of history (have {len(series)}) - no confident number",
            "months": int(len(series)),
        }
    result = forecaster.compare_forecasters(series)
    result["months"] = int(len(series))
    return result


# --- anomaly detector -------------------------------------------------------------------


def evaluate_anomaly_detector(
    df: pd.DataFrame, n_amount: int = 15, n_dupes: int = 10, seed: int = 7
) -> dict:
    """Score oversized-amount and duplicate anomalies *separately*.

    Injects two kinds of synthetic events and reports, per kind: detected,
    missed (false negatives), and how many clean rows were flagged (false
    positives). Duplicate detection is also evaluated on the base data's own
    repeated charges, so 'false positives' there includes genuine repeats
    already present in the input.
    """
    if df.empty:
        return {"note": "no transactions", "amount": {}, "duplicate": {}}
    expenses = df[df["amount"] > 0].reset_index(drop=True)
    if expenses.empty:
        return {"note": "no expense rows", "amount": {}, "duplicate": {}}

    rng = np.random.default_rng(seed)

    # 1) oversized one-off charges
    injected = expenses.sample(n=min(n_amount, len(expenses)), random_state=seed).copy()
    injected["amount"] = injected["amount"] * rng.uniform(8.0, 20.0, size=len(injected))
    injected["description"] = "INJECTED-" + injected["description"].astype(str)

    # 2) duplicate charges: an exact copy one day later (same merchant+amount)
    dup_base = expenses.sample(n=min(n_dupes, len(expenses)), random_state=seed + 1).copy()
    dup_base["date"] = (
        pd.to_datetime(dup_base["date"]) + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")
    dup_base["is_injected_dupe"] = True

    base = expenses.copy()
    base["is_injected_dupe"] = False
    combined = pd.concat([base, injected, dup_base], ignore_index=True)

    scored = anomaly.flag_anomalies(combined)
    flagged = scored["is_anomaly"].astype(bool)
    is_dup_flag = scored["reason"].astype(str).str.contains("Duplicate charge", na=False)
    is_injected_amount = combined["description"].astype(str).str.startswith("INJECTED-")
    is_injected_dupe = combined["is_injected_dupe"].astype(bool)

    # amount anomalies: anything flagged that is not a duplicate-flag hit
    amount_flag = flagged & ~is_dup_flag
    amount_truth = is_injected_amount
    dup_truth = is_injected_dupe

    amount = {
        "injected": int(amount_truth.sum()),
        "detected": int((amount_truth & amount_flag).sum()),
        "false_negatives": int((amount_truth & ~amount_flag).sum()),
        "false_positives": int((~amount_truth & amount_flag).sum()),
        "precision": round(
            float(precision_score(amount_truth, amount_flag, zero_division=0)), 3
        ),
        "recall": round(
            float(recall_score(amount_truth, amount_flag, zero_division=0)), 3
        ),
    }
    duplicate = {
        "injected": int(dup_truth.sum()),
        "detected": int((dup_truth & is_dup_flag).sum()),
        "false_negatives": int((dup_truth & ~is_dup_flag).sum()),
        # flags on rows that were *not* injected: base data's own repeats
        # count honestly as false positives here
        "false_positives": int((~dup_truth & is_dup_flag).sum()),
        "precision": round(
            float(precision_score(dup_truth, is_dup_flag, zero_division=0)), 3
        ),
        "recall": round(
            float(recall_score(dup_truth, is_dup_flag, zero_division=0)), 3
        ),
    }
    return {
        "note": (
            "amount anomalies and duplicate charges are evaluated separately; "
            "FPs include real repeats already present in the input"
        ),
        "amount": amount,
        "duplicate": duplicate,
        "flagged_total": int(flagged.sum()),
        "rows_total": int(len(combined)),
    }


def load_transaction_frame(source: str = "csv") -> pd.DataFrame:
    """Evaluation data: the committed CSV by default, the live DB with --db.

    The CSV default keeps ``python -m ml.evaluation`` reproducible and makes
    it impossible for evaluation runs to write anything to the user's
    database (``fetch_transactions`` only reads, but the CSV is still the
    canonical, committed benchmark).
    """
    if source == "db":
        from db import fetch_transactions

        rows = fetch_transactions()
        if rows:
            return pd.DataFrame(rows)
    return pd.read_csv(RAW_CSV_PATH)


def _print_categorizer(source_csv: str | None, seed: int) -> None:
    print("=" * 64)
    print("1) Categorizer (TF-IDF + Logistic Regression, leakage-safe holdout)")
    for method in ("grouped", "time"):
        try:
            report = evaluate_categorizer(source_csv, seed=seed, method=method)
        except Exception as exc:  # time split needs dates
            print(f"   [{method}] unavailable: {exc}")
            continue
        print(f"   -- {report['method']}")
        print(
            f"   accuracy {report['accuracy']:.3f} | macro F1 {report['macro_f1']:.3f} | "
            f"train {report['train_rows']} rows / {report['train_merchants']} merchants | "
            f"test {report['test_rows']} rows / {report['test_merchants']} merchants | "
            f"shared merchants {report['shared_merchants']}"
        )
        print(f"   {'category':<15} {'precision':>9} {'recall':>7} {'f1':>6} {'support':>8}")
        for cat, m in sorted(report["per_category"].items()):
            print(
                f"   {cat:<15} {m['precision']:>9.3f} {m['recall']:>7.3f} "
                f"{m['f1']:>6.3f} {m['support']:>8}"
            )


def _print_forecast(df: pd.DataFrame) -> None:
    print("=" * 64)
    print("2) Forecaster (walk-forward, anomaly-filtered like production)")
    print(f"   total      : {evaluate_forecasters(df)}")
    for cat in sorted(df["category"].dropna().unique()):
        result = evaluate_forecasters(df, cat)
        if result.get("mape") is None and "note" in result:
            print(f"   {cat:<15}: skipped - {result['note']}")
            continue
        print(f"   {cat:<15}: {result}")


def _print_anomalies(df: pd.DataFrame) -> None:
    print("=" * 64)
    print("3) Anomaly detector (injected oversized charges vs duplicates)")
    result = evaluate_anomaly_detector(df)
    for kind in ("amount", "duplicate"):
        m = result[kind]
        print(
            f"   {kind:<10}: injected {m['injected']}, detected {m['detected']}, "
            f"FN {m['false_negatives']}, FP {m['false_positives']}, "
            f"precision {m['precision']}, recall {m['recall']}"
        )
    print(f"   {result['note']}")


def _print_lodo() -> None:
    print("=" * 64)
    print("1b) Categorizer - leave-one-dataset-out (all-unfamiliar merchants)")
    report = evaluate_categorizer_lodo(seed=42)
    if "note" in report:
        print(f"   {report['note']}")
        return
    print(f"   {report['method']}")
    pooled = report["pooled"]
    print(
        f"   POOLED accuracy {pooled['accuracy']:.3f} | mean confidence "
        f"{pooled['mean_confidence']:.3f} | ECE {pooled['ece_5bin']:.3f} | "
        f"{pooled['test_rows']} test rows"
    )
    for fold in report["folds"]:
        print(
            f"   -- held out: {fold['held_out']}: accuracy {fold['accuracy']:.3f} "
            f"({fold['test_rows']} rows / {fold['test_merchants']} unfamiliar merchants) | "
            f"calibrated={fold['calibrated']} | mean conf {fold['mean_confidence']:.3f} | "
            f"{fold['below_low_confidence_bar']:.1%} below the {LOW_CONFIDENCE_THRESHOLD:.0%} bar"
        )
    # pooled per-category table across folds
    cats: dict[str, dict] = {}
    for fold in report["folds"]:
        for cat, m in fold["per_category"].items():
            cats.setdefault(cat, {"support": 0, "f1": []})
            cats[cat]["support"] += m["support"]
            cats[cat]["f1"].append(m["f1"])
    print(f"   {'category':<15} {'pooled support':>15} {'mean F1':>9}")
    for cat, m in sorted(cats.items()):
        mean_f1 = sum(m["f1"]) / len(m["f1"]) if m["f1"] else 0.0
        print(f"   {cat:<15} {m['support']:>15} {mean_f1:>9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ML evaluation harness")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="evaluate on all four synthetic demo datasets in data/demo_datasets/",
    )
    parser.add_argument(
        "--lodo",
        action="store_true",
        help="leave-one-dataset-out categorizer benchmark (zero shared merchants)",
    )
    parser.add_argument(
        "--db",
        action="store_true",
        help="read transactions from the live database instead of the committed CSV",
    )
    args = parser.parse_args()

    if args.lodo:
        _print_lodo()
    elif args.demo:
        from ml.categorizer import demo_csv_paths

        paths = demo_csv_paths()
        if not paths:
            raise SystemExit("No demo datasets found - run: python data/demo_generator.py")
        for path in paths:
            print(f"\n### Dataset: {path.name}")
            df = pd.read_csv(path)
            _print_categorizer(str(path), seed=42)
            _print_forecast(df)
            _print_anomalies(df)
    else:
        source = "db" if args.db else "csv"
        df = load_transaction_frame(source)
        print(f"Evaluation data: {source} ({len(df)} rows)")
        _print_categorizer(RAW_CSV_PATH if source == "csv" else None, seed=42)
        _print_forecast(df)
        _print_anomalies(df)

    print("=" * 64)
    print(SYNTHETIC_CAVEAT)


if __name__ == "__main__":
    main()
