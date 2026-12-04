"""Fix 2 - conflicting corrections.

History is preserved append-only, but only the *active* (newest) label per
transaction / description key is used for training; superseded corrections
must not act as current labels.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from db import (
    fetch_active_corrections,
    fetch_corrections,
    save_correction,
)


def test_history_preserved_active_is_newest(temp_db):
    save_correction("Swiggy order", "Bills", date="2025-03-01", db_path=temp_db)
    save_correction("Swiggy order", "Food", date="2025-03-02", db_path=temp_db)

    history = fetch_corrections(db_path=temp_db)
    assert len(history) == 2, "correction history must be preserved"

    active = fetch_active_corrections(db_path=temp_db)
    assert len(active) == 1
    assert active[0]["correct_category"] == "Food", "newest correction must win"


def test_training_uses_only_active_label(temp_db):
    from ml.categorizer import load_training_frame
    import db as database

    save_correction("Swiggy order", "Bills", db_path=temp_db)
    save_correction("Swiggy order", "Food", db_path=temp_db)

    csv_path = Path(temp_db).parent / "tiny.csv"
    pd.DataFrame(
        {
            "description": ["Uber ride", "Aldi supermarket"],
            "category": ["Travel", "Groceries"],
        }
    ).to_csv(csv_path, index=False)

    with database.use_db(temp_db):
        training = load_training_frame(csv_path)

    swiggy_rows = training[training["description"] == "Swiggy order"]
    assert len(swiggy_rows) == 1, "superseded corrections leaked into training"
    assert swiggy_rows.iloc[0]["category"] == "Food"


def test_transaction_keyed_corrections(temp_db):
    save_correction("Amazon order", "Shopping", transaction_id=11, db_path=temp_db)
    save_correction("Amazon order", "Others", transaction_id=11, db_path=temp_db)

    active = fetch_active_corrections(db_path=temp_db)
    assert len(active) == 1
    assert active[0]["correct_category"] == "Others"
    assert active[0]["transaction_id"] == 11


def test_similar_descriptions_keep_independent_categories(temp_db):
    """Correcting one merchant must not change the label of another."""
    save_correction("Swiggy order", "Food", db_path=temp_db)
    save_correction("Swiggy order 2", "Others", db_path=temp_db)

    active = {c["description"]: c["correct_category"] for c in fetch_active_corrections(db_path=temp_db)}
    assert active["Swiggy order"] == "Food"
    assert active["Swiggy order 2"] == "Others"


def test_retrain_after_conflicting_corrections(temp_db, isolated_env, finance_tools_fresh):
    """Retraining twice with contradictory labels ends on the newest one."""
    import db as database
    from tools import finance_tools

    save_correction("Zomato order", "Bills", db_path=database.DB_PATH)
    result = finance_tools.retrain_categorizer()
    assert result["rows"] > 0

    save_correction("Zomato order", "Food", db_path=database.DB_PATH)
    model = finance_tools.retrain_categorizer()
    assert model["rows"] > 0

    category, confidence = finance_tools._get_model().predict_one("Zomato order")
    assert category == "Food", f"model learned the superseded label ({category})"
