"""Streamlit AppTest smoke test.

Runs the real ``app.py`` against a temporary database seeded with demo rows -
the user's data directory is never touched (conftest redirects the paths).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def _seed(tmp_path):
    import pandas as pd

    import db as database
    from tools import finance_tools
    from tools.importer import import_rows

    demo = pd.read_csv(
        Path(__file__).resolve().parents[1] / "data" / "demo_datasets" / "student_campus.csv"
    )
    result = import_rows(
        demo[["date", "description", "amount"]].to_dict("records"),
        filename="student_campus.csv",
    )
    assert result["inserted"] > 0
    finance_tools.categorize_transactions_tool()
    return result


def test_app_boots_with_data(tmp_path, monkeypatch):
    import db as database
    import ml.model_store

    db_file = tmp_path / "smoke.db"
    monkeypatch.setattr(database, "DB_PATH", db_file)
    monkeypatch.setattr(ml.model_store, "MODELS_DIR", tmp_path / "models")
    database.init_db(db_file)
    token = database.set_active_db(db_file)
    _seed(tmp_path)
    try:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180
        )
        at.run()
        assert not at.exception, f"app raised: {at.exception}"
        assert at.title[0].value == "Personal Finance Agent"
        # the dashboard must have found the seeded rows (period metric rendered)
        assert len(at.metric) >= 4
        assert len(at.tabs) >= 1
    finally:
        database.reset_active_db(token)


def test_app_boots_empty(tmp_path, monkeypatch):
    """Fresh install: no data -> friendly info + st.stop, no crash."""
    import db as database
    import ml.model_store

    db_file = tmp_path / "empty.db"
    monkeypatch.setattr(database, "DB_PATH", db_file)
    monkeypatch.setattr(ml.model_store, "MODELS_DIR", tmp_path / "models")
    token = database.set_active_db(db_file)
    try:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120
        )
        at.run()
        assert not at.exception, f"app raised: {at.exception}"
        assert at.info, "empty-state info message missing"
    finally:
        database.reset_active_db(token)
