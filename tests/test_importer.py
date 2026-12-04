"""Fix 1 - idempotent imports.

Re-importing the same CSV must not duplicate rows; two legitimate identical
purchases inside one file must be stored and flagged, never discarded.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from db import count_transactions, fetch_import_batches
from ml import anomaly
from tools.importer import import_rows


ROWS = [
    {"date": "2025-03-01", "description": "Swiggy order", "amount": 250.0},
    {"date": "2025-03-02", "description": "Uber ride", "amount": 130.0},
    {"date": "2025-03-03", "description": "Aldi supermarket", "amount": 1800.0},
]


def test_same_file_twice_does_not_double(temp_db):
    first = import_rows(ROWS, filename="statement.csv", db_path=temp_db)
    assert first["inserted"] == 3
    assert count_transactions(db_path=temp_db) == 3

    second = import_rows(ROWS, filename="statement.csv", db_path=temp_db)
    assert second["already_imported"] is True
    assert second["inserted"] == 0
    assert count_transactions(db_path=temp_db) == 3, "re-import doubled the transactions"


def test_same_rows_different_filename_still_no_double(temp_db):
    """A re-download with a different name but identical content is a no-op."""
    import_rows(ROWS, filename="a.csv", db_path=temp_db)
    result = import_rows(ROWS, filename="b.csv", db_path=temp_db)
    assert result["inserted"] == 0
    assert count_transactions(db_path=temp_db) == 3


def test_shuffled_order_still_idempotent(temp_db):
    """Row-level dedup catches re-uploads even when the fingerprint differs."""
    import_rows(ROWS, db_path=temp_db)
    shuffled = list(reversed(ROWS))
    result = import_rows(shuffled, filename="shuffled.csv", db_path=temp_db)
    assert result["already_imported"] is False  # different fingerprint...
    assert result["inserted"] == 0  # ...but row-level overlap caught it
    assert count_transactions(db_path=temp_db) == 3


def test_partial_overlap_imports_only_new_rows(temp_db):
    import_rows(ROWS, db_path=temp_db)
    extended = ROWS + [{"date": "2025-03-04", "description": "Netflix subscription", "amount": 500.0}]
    result = import_rows(extended, filename="next_month.csv", db_path=temp_db)
    assert result["inserted"] == 1
    assert result["skipped_existing"] == 3
    assert count_transactions(db_path=temp_db) == 4


def test_two_legitimate_identical_purchases_are_kept_and_flagged(temp_db):
    """Same day, same merchant, same amount twice in ONE file = both stored."""
    rows = [
        {"date": "2025-03-05", "description": "Pizza Hut delivery", "amount": 1200.0},
        {"date": "2025-03-05", "description": "Pizza Hut delivery", "amount": 1200.0},
    ]
    result = import_rows(rows, db_path=temp_db)
    assert result["inserted"] == 2, "legitimate identical purchases were dropped"
    assert len(result["ambiguous_duplicates"]) == 1
    assert result["ambiguous_duplicates"][0]["description"] == "Pizza Hut delivery"
    assert count_transactions(db_path=temp_db) == 2


def test_import_batches_are_recorded(temp_db):
    import_rows(ROWS, filename="statement.csv", db_path=temp_db)
    batches = fetch_import_batches(db_path=temp_db)
    assert len(batches) == 1
    assert batches[0]["filename"] == "statement.csv"
    assert batches[0]["rows_inserted"] == 3


def test_reimport_does_not_cause_duplicate_anomaly_wave(temp_db):
    """Fix 8 regression: re-importing must not create false duplicate alerts."""
    seeded = [
        {"date": "2025-03-01", "description": "Swiggy order", "amount": 250.0, "category": "Food"},
        {"date": "2025-03-02", "description": "Swiggy order", "amount": 250.0, "category": "Food"},  # planted dup
    ]
    import_rows(seeded, db_path=temp_db)

    from db import fetch_transactions

    def anomaly_count():
        frame = pd.DataFrame(fetch_transactions(db_path=temp_db))
        scored = anomaly.flag_anomalies(frame)
        return int(scored["is_anomaly"].sum())

    before = anomaly_count()
    import_rows(seeded, filename="again.csv", db_path=temp_db)
    after = anomaly_count()
    assert before == after, "re-import changed the anomaly count (false duplicate wave)"
    assert count_transactions(db_path=temp_db) == 2
