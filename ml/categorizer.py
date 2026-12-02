"""Expense categorizer (baseline: TF-IDF + Logistic Regression).

Input is a raw merchant/description string; output is ``(category, confidence)``.
The optional DistilBERT upgrade lives in :mod:`ml.bert_categorizer` and shares
the same interface.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from config import RAW_CSV_PATH
from db import fetch_corrections
from ml import model_store

MODEL_FILE = "categorizer.joblib"

_NON_WORD = re.compile(r"[^a-z\s]+")
_WHITESPACE = re.compile(r"\s+")


def clean_description(text: str) -> str:
    """Lowercase and strip digits/symbols so the vectorizer sees clean tokens."""
    text = str(text).lower()
    text = _NON_WORD.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def build_pipeline() -> Pipeline:
    """TF-IDF (unigrams + bigrams) -> multinomial Logistic Regression."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=4.0)),
        ]
    )


class ExpenseCategorizer:
    """Thin, picklable wrapper around the TF-IDF + LogReg pipeline."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline = pipeline or build_pipeline()

    # --- training -------------------------------------------------------

    def fit(self, descriptions: Sequence[str], labels: Sequence[str]) -> "ExpenseCategorizer":
        cleaned = [clean_description(d) for d in descriptions]
        self.pipeline.fit(cleaned, list(labels))
        return self

    # --- inference ------------------------------------------------------

    def predict_one(self, description: str) -> tuple[str, float]:
        """Return the most likely category and its probability."""
        proba = self.pipeline.predict_proba([clean_description(description)])[0]
        idx = int(np.argmax(proba))
        return str(self.pipeline.classes_[idx]), float(proba[idx])

    def predict(self, descriptions: Sequence[str]) -> list[tuple[str, float]]:
        return [self.predict_one(d) for d in descriptions]

    # --- evaluation -----------------------------------------------------

    def evaluate(self, descriptions: Sequence[str], labels: Sequence[str]) -> dict:
        """Accuracy, macro F1 and a confusion matrix DataFrame."""
        predictions = [category for category, _ in self.predict(descriptions)]
        classes = [str(c) for c in self.pipeline.classes_]
        matrix = confusion_matrix(list(labels), predictions, labels=classes)
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro")),
            "confusion_matrix": pd.DataFrame(matrix, index=classes, columns=classes),
            "classes": classes,
        }

    # --- persistence ----------------------------------------------------

    def save(self) -> Path:
        return model_store.save_model(self, MODEL_FILE)

    @classmethod
    def load(cls) -> "ExpenseCategorizer":
        model = model_store.load_model(MODEL_FILE)
        if not isinstance(model, ExpenseCategorizer):
            raise TypeError(f"models/{MODEL_FILE} does not contain an ExpenseCategorizer.")
        return model


# --- dataset helpers ----------------------------------------------------------


def load_training_frame(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Labelled rows = committed CSV ground truth + every user correction."""
    path = Path(csv_path) if csv_path else RAW_CSV_PATH
    frame = pd.read_csv(path, usecols=["description", "category"]).dropna()
    corrections = pd.DataFrame(fetch_corrections())
    if not corrections.empty:
        corrections = corrections.rename(columns={"correct_category": "category"})
        corrections = corrections[["description", "category"]]
        frame = pd.concat([frame, corrections], ignore_index=True)
    return frame.reset_index(drop=True)


def train_from_dataframe(frame: pd.DataFrame, save: bool = True) -> ExpenseCategorizer:
    """Fit on a (description, category) frame; optionally persist the model."""
    model = ExpenseCategorizer()
    model.fit(frame["description"].tolist(), frame["category"].tolist())
    if save:
        model.save()
    return model
