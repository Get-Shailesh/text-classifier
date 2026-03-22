"""
tests/test_all.py — Unit and integration tests.

Concepts: pytest, fixtures, parametrize, httpx async client,
          mocking, assert patterns, TestClient for FastAPI.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

# Make sure imports resolve from project root
sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ["USE_MOCK"] = "true"   # always use mock in tests

from fastapi.testclient import TestClient
from app.classifier import MockTextClassifier, PredictionResult
from app.data_processor import DataProcessor, DataConfig
from app.main import app


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def classifier():
    """Reuse one classifier across all tests in this module."""
    return MockTextClassifier(model_name="mock-model").load()


@pytest.fixture(scope="module")
def client():
    """FastAPI test client — runs the full app without a real server."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_csv(tmp_path):
    """Creates a temporary CSV file for data processor tests."""
    csv_content = """text,label
I love this!,positive
Terrible product.,negative
It's okay.,neutral
Really great!,positive
Completely broken.,negative
"""
    f = tmp_path / "test_dataset.csv"
    f.write_text(csv_content)
    return str(f)


# ── Classifier tests ──────────────────────────────────────────────────────────

class TestMockClassifier:

    def test_load_returns_self(self):
        clf = MockTextClassifier(model_name="mock")
        result = clf.load()
        assert result is clf, ".load() should return self for chaining"

    def test_predict_returns_result(self, classifier):
        result = classifier.predict("I love this!")
        assert isinstance(result, PredictionResult)
        assert result.label in ["positive", "negative", "neutral"]
        assert 0.0 <= result.confidence <= 1.0

    def test_predict_positive_text(self, classifier):
        result = classifier.predict("Amazing! I love this product!")
        assert result.label == "positive"

    def test_predict_negative_text(self, classifier):
        result = classifier.predict("Terrible! I hate this garbage.")
        assert result.label == "negative"

    def test_all_scores_sum_approx_one(self, classifier):
        result = classifier.predict("This is great!")
        total = sum(result.all_scores.values())
        assert abs(total - 1.0) < 0.05

    def test_predict_empty_raises(self, classifier):
        with pytest.raises(ValueError, match="empty"):
            classifier.predict("")

    def test_predict_whitespace_raises(self, classifier):
        with pytest.raises(ValueError):
            classifier.predict("   ")

    @pytest.mark.parametrize("text,expected_label", [
        ("I love this amazing product!", "positive"),
        ("This is terrible and awful waste.", "negative"),
    ])
    def test_predict_parametrized(self, classifier, text, expected_label):
        result = classifier.predict(text)
        assert result.label == expected_label

    def test_batch_predict(self, classifier):
        texts = ["Love it!", "Hate it!", "It's fine."]
        results = classifier.predict_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, PredictionResult) for r in results)

    def test_evaluate_returns_metrics(self, classifier):
        texts = ["I love it!", "I hate it!"]
        true_labels = ["positive", "negative"]
        metrics = classifier.evaluate(texts, true_labels)
        assert "accuracy" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_repr_shows_status(self, classifier):
        r = repr(classifier)
        assert "loaded" in r


# ── Data processor tests ──────────────────────────────────────────────────────

class TestDataProcessor:

    def test_load_returns_dataframe(self, sample_csv):
        config = DataConfig(data_path=sample_csv)
        processor = DataProcessor(config)
        df = processor.load()
        assert isinstance(df, pd.DataFrame)
        assert "text" in df.columns and "label" in df.columns

    def test_clean_removes_duplicates(self):
        df = pd.DataFrame({
            "text": ["hello", "hello", "world"],
            "label": ["pos", "pos", "neg"]
        })
        processor = DataProcessor(DataConfig())
        cleaned = processor.clean(df)
        assert len(cleaned) == 2

    def test_clean_removes_nulls(self):
        df = pd.DataFrame({
            "text": ["hello", None, "world"],
            "label": ["pos", "neg", "neg"]
        })
        processor = DataProcessor(DataConfig())
        cleaned = processor.clean(df)
        assert len(cleaned) == 2

    def test_encode_labels_returns_array(self, sample_csv):
        config = DataConfig(data_path=sample_csv)
        processor = DataProcessor(config)
        df = processor.load()
        encoded = processor.encode_labels(df)
        assert isinstance(encoded, np.ndarray)
        assert encoded.dtype in [np.int32, np.int64, np.int8]

    def test_process_returns_valid_split(self, tmp_path):
        # Stratified split needs: test_size × n_samples >= n_classes (3)
        # and at least 2 samples per class. Use 12 rows (4 per class) to be safe.
        rows = (
            ["I love this!", "positive"],
            ["Really great!", "positive"],
            ["Absolutely amazing!", "positive"],
            ["Best ever!", "positive"],
            ["Terrible product.", "negative"],
            ["Completely broken.", "negative"],
            ["Awful quality.", "negative"],
            ["Worst purchase.", "negative"],
            ["It's okay.", "neutral"],
            ["Pretty average.", "neutral"],
            ["Nothing special.", "neutral"],
            ["Mediocre at best.", "neutral"],
        )
        lines = "text,label\n" + "\n".join(f"{r[0]},{r[1]}" for r in rows)
        f = tmp_path / "bigger.csv"
        f.write_text(lines)
        config = DataConfig(data_path=str(f), test_size=0.25)
        processor = DataProcessor(config)
        data = processor.process()
        assert len(data.train_texts) > 0
        assert len(data.val_texts) > 0
        assert len(data.label_names) == 3

    def test_missing_file_raises(self):
        config = DataConfig(data_path="nonexistent.csv")
        processor = DataProcessor(config)
        with pytest.raises(FileNotFoundError):
            processor.load()


# ── FastAPI endpoint tests ────────────────────────────────────────────────────

class TestAPI:

    def test_health_endpoint(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

    def test_predict_positive(self, client):
        r = client.post("/predict", json={"text": "I love this amazing product!"})
        assert r.status_code == 200
        body = r.json()
        assert "label" in body
        assert "confidence" in body
        assert "all_scores" in body
        assert "latency_ms" in body

    def test_predict_empty_text_rejected(self, client):
        r = client.post("/predict", json={"text": ""})
        assert r.status_code == 422   # Pydantic validation error

    def test_predict_batch(self, client):
        r = client.post("/predict/batch", json={
            "texts": ["I love it!", "I hate it!", "It's fine."]
        })
        assert r.status_code == 200
        body = r.json()
        assert body["total"] == 3
        assert len(body["results"]) == 3

    def test_evaluate_endpoint(self, client):
        r = client.get("/evaluate")
        assert r.status_code == 200
        body = r.json()
        assert "accuracy" in body
        assert 0.0 <= body["accuracy"] <= 1.0

    def test_labels_endpoint(self, client):
        r = client.get("/labels")
        assert r.status_code == 200
        assert "labels" in r.json()

    def test_predict_missing_field_rejected(self, client):
        r = client.post("/predict", json={})
        assert r.status_code == 422

    def test_docs_accessible(self, client):
        r = client.get("/docs")
        assert r.status_code == 200
