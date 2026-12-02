"""Joblib persistence helpers for trained models.

All model files live in ``models/`` and are gitignored; they are rebuilt
from the committed CSV plus user corrections in seconds.
"""
from __future__ import annotations

from pathlib import Path

import joblib

from config import MODELS_DIR


def model_path(name: str) -> Path:
    """Return ``models/<name>`` (creating the directory when needed)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR / name


def save_model(obj: object, name: str) -> Path:
    """Pickle ``obj`` to ``models/<name>`` and return the path."""
    path = model_path(name)
    joblib.dump(obj, path)
    return path


def load_model(name: str):
    """Load ``models/<name>`` or raise a friendly FileNotFoundError."""
    path = model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"No saved model '{name}' - train it first.")
    return joblib.load(path)


def model_exists(name: str) -> bool:
    return model_path(name).exists()


def clear_models() -> None:
    """Delete every saved .joblib file (used before a full retrain)."""
    for path in MODELS_DIR.glob("*.joblib"):
        path.unlink()
