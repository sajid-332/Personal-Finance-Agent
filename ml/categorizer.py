"""Expense categorizer: TF-IDF (word + char) + Logistic Regression, calibrated.

Input is a raw merchant/description string; output is ``(category, confidence)``.

Design decisions, validated by offline experiments (scripts/exp_*.py):

* **Features**: word unigrams+bigrams *plus* character 3-5 grams. Word features
  carry the category signal ('fare', 'wifi', 'medical'), char n-grams let the
  model recognize morphological variants of unseen merchants. Word-only
  reaches 74.6% on the leave-one-dataset-out benchmark, word+char 80.0%.
* **Confidence**: the raw max class probability is *recalibrated* with an
  isotonic regression fitted on out-of-fold predictions of the training data
  (merchant-grouped folds, no training row is scored by a model that saw it).
  The displayed number therefore estimates the probability the category is
  correct, not a raw model score. The calibrator is optional: a model trained
  without calibration data keeps the raw probability and says so.
* **Rules stay rules**: income/refund/salary handling lives in
  ``tools/finance_tools`` and ``db`` keyword classification; the model here is
  expense-only and never predicts Income. A rule-selected category has no
  model score and must not be displayed as model confidence.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from config import DEMO_DATA_DIR, RAW_CSV_PATH
from db import fetch_active_corrections
from ml import model_store

MODEL_FILE = "categorizer.joblib"

_NON_WORD = re.compile(r"[^a-z\s]+")
_WHITESPACE = re.compile(r"\s+")

# Hyperparameters fixed by inner-CV experiments; no test-set tuning.
_MODEL_C = 10.0
_CALIBRATION_FOLDS = 5


def clean_description(text: str) -> str:
    """Lowercase and strip digits/symbols so the vectorizer sees clean tokens."""
    text = str(text).lower()
    text = _NON_WORD.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def build_pipeline() -> Pipeline:
    """Word (1-2 grams) + char (3-5 grams) TF-IDF -> Logistic Regression."""
    return Pipeline(
        [
            (
                "tfidf",
                FeatureUnion(
                    [
                        ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
                        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=3000, C=_MODEL_C)),
        ]
    )


class ExpenseCategorizer:
    """Thin, picklable wrapper around the TF-IDF + LogReg pipeline."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline = pipeline or build_pipeline()
        # Confidence calibrator: maps the raw max probability to an estimated
        # P(correct), fitted on out-of-fold training predictions. None until
        # the training entry point calibrates it (see ``fit_calibrated``).
        self.calibrator: IsotonicRegression | None = None
        # Training metadata (filled by the training entry points, persisted
        # with the model so the UI can show what the model was trained on).
        self.trained_rows: int | None = None
        self.trained_at: str | None = None
        self.training_source: str | None = None

    # --- training -------------------------------------------------------

    def fit(self, descriptions: Sequence[str], labels: Sequence[str]) -> "ExpenseCategorizer":
        """Fit the pipeline; confidence stays raw until ``fit_calibrated``."""
        cleaned = [clean_description(d) for d in descriptions]
        self.pipeline.fit(cleaned, list(labels))
        self.calibrator = None
        return self

    def fit_calibrated(
        self, descriptions: Sequence[str], labels: Sequence[str]
    ) -> "ExpenseCategorizer":
        """Fit the pipeline and calibrate confidence on out-of-fold predictions.

        The calibrator is fitted on merchant-grouped out-of-fold predictions:
        every training row is scored by a model that did not see that row, so
        the confidence-vs-correctness mapping describes unseen merchants. The
        final pipeline is then fitted on all rows (accuracy is unaffected);
        only the confidence mapping uses the OOF data.

        Requires enough distinct descriptions for ``_CALIBRATION_FOLDS``
        merchant groups; otherwise confidence stays raw and ``calibrated``
        reports False.
        """
        cleaned = [clean_description(d) for d in descriptions]
        groups = [clean_description(d) for d in descriptions]
        self.pipeline.fit(cleaned, list(labels))
        self.calibrator = None
        n_groups = len(set(groups))
        if n_groups < _CALIBRATION_FOLDS * 2:
            return self  # too few distinct merchants to calibrate honestly
        try:
            splitter = GroupKFold(n_splits=_CALIBRATION_FOLDS)
            oof = cross_val_predict(
                build_pipeline(), cleaned, list(labels),
                cv=splitter, groups=groups, method="predict_proba",
            )
            preds_idx = oof.argmax(axis=1)
            classes = np.array(self.pipeline.classes_)
            oof_correct = (classes[preds_idx] == np.array(labels)).astype(float)
            oof_conf = oof.max(axis=1)
            self.calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof_conf, oof_correct)
        except Exception:  # calibration is best-effort; never block training
            self.calibrator = None
        return self

    @property
    def calibrated(self) -> bool:
        """True when the displayed confidence is OOF-calibrated."""
        return self.calibrator is not None

    # --- inference ------------------------------------------------------

    def _raw_proba(self, description: str) -> np.ndarray:
        return self.pipeline.predict_proba([clean_description(description)])[0]

    def predict_one(self, description: str) -> tuple[str, float]:
        """Most likely category and the *calibrated* confidence when available.

        The returned number is the model's estimated probability the category
        is correct (OOF-calibrated); without a calibrator it is the raw max
        class probability and ``calibrated`` is False.
        """
        proba = self._raw_proba(description)
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])
        if self.calibrator is not None:
            confidence = float(self.calibrator.predict([confidence])[0])
        return str(self.pipeline.classes_[idx]), confidence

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


# --- dataset helpers ----------------------------------------------------------------


def demo_csv_paths() -> list[Path]:
    """The four synthetic demo datasets in ``data/demo_datasets/``."""
    if not DEMO_DATA_DIR.exists():
        return []
    return sorted(DEMO_DATA_DIR.glob("*.csv"))


def load_training_frame(
    csv_path: Path | str | None = None,
    include_demo: bool = False,
) -> pd.DataFrame:
    """Labelled rows = committed CSV ground truth + every *active* correction.

    ``include_demo=True`` explicitly folds in the synthetic demo datasets
    from ``data/demo_datasets/``. It is opt-in so evaluation rows can never
    sneak into a normal training run by accident. Superseded corrections are
    excluded - only the newest label per transaction/description key counts
    (see ``db.fetch_active_corrections``).
    """
    from db import init_db  # local import: db imports nothing from ml

    init_db()  # ensure tables exist even on a fresh redirected DB path
    path = Path(csv_path) if csv_path else RAW_CSV_PATH
    frames = [pd.read_csv(path, usecols=["description", "category"]).dropna()]
    if include_demo:
        for demo_path in demo_csv_paths():
            frames.append(
                pd.read_csv(demo_path, usecols=["description", "category"]).dropna()
            )
    frame = pd.concat(frames, ignore_index=True)
    corrections = pd.DataFrame(fetch_active_corrections())
    if not corrections.empty:
        corrections = corrections.rename(columns={"correct_category": "category"})
        corrections = corrections[["description", "category"]]
        frame = pd.concat([frame, corrections], ignore_index=True)
    return frame.reset_index(drop=True)


def train_from_dataframe(frame: pd.DataFrame, save: bool = True) -> ExpenseCategorizer:
    """Fit (and calibrate) on a (description, category) frame; optionally persist."""
    model = ExpenseCategorizer()
    model.fit_calibrated(frame["description"].tolist(), frame["category"].tolist())
    if save:
        model.save()
    return model
