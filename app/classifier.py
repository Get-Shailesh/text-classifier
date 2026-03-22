"""
classifier.py — Wraps a HuggingFace transformer in a clean Python class.

Concepts: OOP / inheritance, HuggingFace pipeline, NumPy softmax,
          dataclasses, type hints, error handling, __repr__.
"""

import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """
    A structured result object returned for every prediction.
    Dataclass gives us __init__, __repr__, and type safety for free.
    """
    text: str
    label: str
    confidence: float
    all_scores: dict[str, float]

    def __repr__(self) -> str:
        return (
            f"PredictionResult("
            f"label='{self.label}', "
            f"confidence={self.confidence:.3f}, "
            f"text='{self.text[:40]}...')"
        )


class TextClassifier:
    """
    Wraps a HuggingFace sentiment/classification model.

    Designed to be:
      - Lazy-loaded  : model downloads only when .load() is called
      - Stateless    : each predict() call is independent
      - Extensible   : subclass and override _postprocess() for custom label mapping
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
        label_map: Optional[dict[str, str]] = None,
        max_length: int = 128,
        device: int = -1,          # -1 = CPU, 0 = first GPU
    ):
        self.model_name = model_name
        self.label_map = label_map or {}   # optional remapping of model output labels
        self.max_length = max_length
        self.device = device
        self._pipeline = None              # lazy: not loaded until .load() is called

    def load(self) -> "TextClassifier":
        """
        Download and initialise the HuggingFace pipeline.
        Returns self so you can chain: classifier = TextClassifier().load()
        """
        # Import here to keep startup fast if model isn't needed yet
        from transformers import pipeline

        logger.info(f"Loading model: {self.model_name}")
        self._pipeline = pipeline(
            task="text-classification",
            model=self.model_name,
            device=self.device,
            top_k=None,            # return scores for ALL labels, not just the top one
            truncation=True,
            max_length=self.max_length,
        )
        logger.info("Model loaded successfully")
        return self

    def _check_loaded(self) -> None:
        if self._pipeline is None:
            raise RuntimeError("Model not loaded. Call .load() first.")

    def _postprocess(self, raw_outputs: list[dict]) -> dict[str, float]:
        """
        Convert raw HuggingFace outputs → a clean {label: score} dict.
        Also applies optional label remapping (e.g. LABEL_0 → negative).
        """
        scores: dict[str, float] = {}
        for item in raw_outputs:
            label = item["label"].lower()
            label = self.label_map.get(label, label)   # remap if mapping provided
            scores[label] = round(float(item["score"]), 4)
        return scores

    def predict(self, text: str) -> PredictionResult:
        """Classify a single text string."""
        self._check_loaded()

        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        raw: list[list[dict]] = self._pipeline([text])   # pipeline returns list of lists
        scores = self._postprocess(raw[0])

        best_label = max(scores, key=scores.get)         # label with highest score
        return PredictionResult(
            text=text,
            label=best_label,
            confidence=scores[best_label],
            all_scores=scores,
        )

    def predict_batch(self, texts: list[str]) -> list[PredictionResult]:
        """
        Classify a batch of texts efficiently.
        The HuggingFace pipeline handles batching internally.
        """
        self._check_loaded()

        if not texts:
            return []

        # Filter out empty strings, keeping track of original indices
        valid = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        if not valid:
            raise ValueError("All input texts are empty.")

        indices, clean_texts = zip(*valid)
        raw_batch: list[list[dict]] = self._pipeline(list(clean_texts))

        results = []
        for raw in raw_batch:
            scores = self._postprocess(raw)
            best_label = max(scores, key=scores.get)
            results.append(PredictionResult(
                text=clean_texts[len(results)],
                label=best_label,
                confidence=scores[best_label],
                all_scores=scores,
            ))
        return results

    def evaluate(
        self,
        texts: list[str],
        true_labels: list[str],
    ) -> dict[str, float]:
        """
        Run predictions on a validation set and return accuracy metrics.
        Uses NumPy for fast array-level comparisons.
        """
        self._check_loaded()
        results = self.predict_batch(texts)

        predicted = np.array([r.label for r in results])
        ground_truth = np.array(true_labels)
        accuracy = float(np.mean(predicted == ground_truth))

        # Per-class accuracy
        per_class: dict[str, float] = {}
        for label in np.unique(ground_truth):
            mask = ground_truth == label
            per_class[label] = float(np.mean(predicted[mask] == ground_truth[mask]))

        metrics = {"accuracy": round(accuracy, 4), **{f"{k}_acc": round(v, 4) for k, v in per_class.items()}}
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics

    def __repr__(self) -> str:
        status = "loaded" if self._pipeline else "not loaded"
        return f"TextClassifier(model='{self.model_name}', status={status})"


class MockTextClassifier(TextClassifier):
    """
    Offline mock — simulates predictions using keyword heuristics.
    Use this in tests or when HuggingFace Hub is unreachable.
    In production, swap back to TextClassifier with a real model name.
    """

    def load(self) -> "MockTextClassifier":
        logger.info("Mock mode: no model download needed")
        self._pipeline = "mock"    # truthy sentinel so _check_loaded() passes
        return self

    def _mock_score(self, text: str) -> dict[str, float]:
        t = text.lower()
        pos_words = ["love", "great", "amazing", "fantastic", "best", "happy",
                     "excellent", "outstanding", "perfect", "good"]
        neg_words = ["terrible", "awful", "worst", "hate", "bad", "broke",
                     "garbage", "disappointed", "waste", "broken"]
        pos = sum(1 for w in pos_words if w in t)
        neg = sum(1 for w in neg_words if w in t)
        total = max(pos + neg, 1)
        pos_score = round(pos / total, 3)
        neg_score = round(neg / total, 3)
        neu_score = round(1 - pos_score - neg_score, 3)
        return {"positive": pos_score, "negative": neg_score, "neutral": max(neu_score, 0)}

    def predict(self, text: str) -> PredictionResult:
        self._check_loaded()
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")
        scores = self._mock_score(text)
        best = max(scores, key=scores.get)
        return PredictionResult(text=text, label=best, confidence=scores[best], all_scores=scores)

    def predict_batch(self, texts: list[str]) -> list[PredictionResult]:
        return [self.predict(t) for t in texts if t and t.strip()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Use MockTextClassifier for offline environments (e.g. this sandbox)
    # In production with internet: replace with TextClassifier(...).load()
    classifier = MockTextClassifier(
        model_name="distilbert-base-uncased-finetuned-sst-2-english",
    ).load()

    test_texts = [
        "I absolutely love this product!",
        "This is terrible, complete waste of money.",
        "It's okay, nothing special.",
    ]

    print("\n── Single predictions ──────────────────")
    for text in test_texts:
        result = classifier.predict(text)
        print(result)

    print("\n── Batch prediction ──────────────────")
    batch_results = classifier.predict_batch(test_texts)
    for r in batch_results:
        print(f"  [{r.label:8s} {r.confidence:.2f}]  {r.text}")
