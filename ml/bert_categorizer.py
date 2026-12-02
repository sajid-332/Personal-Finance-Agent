"""Optional DistilBERT upgrade for the expense categorizer.

Everything is import-guarded: when ``transformers`` / ``torch`` are not
installed (CPU-only machines, quick demos) the factory below transparently
falls back to the TF-IDF baseline so the rest of the app keeps working.
"""
from __future__ import annotations

import logging
from typing import Sequence

from config import CATEGORIES
from ml.categorizer import ExpenseCategorizer

logger = logging.getLogger(__name__)

try:  # pragma: no cover - depends on the environment
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    HAS_BERT = True
except ImportError:
    HAS_BERT = False

MODEL_NAME = "distilbert-base-uncased"


class DistilBertCategorizer:
    """DistilBERT text classifier with the same interface as the baseline."""

    def __init__(self) -> None:
        if not HAS_BERT:
            raise RuntimeError("transformers/torch are not installed - use the TF-IDF baseline.")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(CATEGORIES)
        )
        self.label2id = {c: i for i, c in enumerate(CATEGORIES)}
        self.id2label = {i: c for c, i in self.label2id.items()}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    # --- training -------------------------------------------------------

    def fit(
        self,
        descriptions: Sequence[str],
        labels: Sequence[str],
        epochs: int = 3,
        batch_size: int = 16,
        lr: float = 2e-5,
    ) -> "DistilBertCategorizer":
        targets = torch.tensor(
            [self.label2id.get(str(label), self.label2id["Others"]) for label in labels]
        )
        encoded = self.tokenizer(
            list(descriptions),
            truncation=True,
            padding=True,
            max_length=32,
            return_tensors="pt",
        )
        dataset = torch.utils.data.TensorDataset(
            encoded["input_ids"], encoded["attention_mask"], targets
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.model.train()
        for epoch in range(epochs):
            running_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                input_ids, attention_mask, y = (b.to(self.device) for b in batch)
                loss = self.model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=y
                ).loss
                loss.backward()
                optimizer.step()
                running_loss += float(loss)
            logger.info("epoch %d - loss %.4f", epoch + 1, running_loss / max(1, len(loader)))
        return self

    # --- inference ------------------------------------------------------

    @torch.no_grad()
    def predict_one(self, description: str) -> tuple[str, float]:
        encoded = self.tokenizer(
            str(description), truncation=True, padding=True, max_length=32, return_tensors="pt"
        ).to(self.device)
        probs = torch.softmax(self.model(**encoded).logits, dim=-1)[0]
        idx = int(probs.argmax())
        return self.id2label[idx], float(probs[idx])

    def predict(self, descriptions: Sequence[str]) -> list[tuple[str, float]]:
        return [self.predict_one(d) for d in descriptions]

    # --- evaluation -----------------------------------------------------

    def evaluate(self, descriptions: Sequence[str], labels: Sequence[str]) -> dict:
        import pandas as pd
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

        predictions = [category for category, _ in self.predict(descriptions)]
        matrix = confusion_matrix(list(labels), predictions, labels=CATEGORIES)
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro")),
            "confusion_matrix": pd.DataFrame(matrix, index=CATEGORIES, columns=CATEGORIES),
            "classes": list(CATEGORIES),
        }


def load_categorizer(prefer: str = "baseline"):
    """Factory: ``prefer='bert'`` uses DistilBERT when available, else baseline."""
    if prefer == "bert" and HAS_BERT:
        logger.info("Using DistilBERT categorizer (device may be CPU - expect slower inference).")
        return DistilBertCategorizer()
    return ExpenseCategorizer()
