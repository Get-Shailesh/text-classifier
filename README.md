# Text Classifier API

A production-style sentiment / text classification service built with:

- **HuggingFace Transformers** — pretrained DistilBERT model
- **FastAPI** — HTTP API with auto-generated docs
- **Pandas + NumPy** — data loading and preprocessing
- **pytest** — 26 unit and integration tests

---

## Project structure

```
text-classifier/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app and all endpoints
│   ├── classifier.py      # HuggingFace model wrapper class
│   └── data_processor.py  # Pandas/NumPy data pipeline
├── data/
│   └── dataset.csv        # Sample labelled dataset (30 rows)
├── tests/
│   ├── __init__.py
│   └── test_all.py        # 26 pytest tests
├── .env.example           # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Clone and set up environment

```bash
git clone https://github.com/YOUR_USERNAME/text-classifier.git
cd text-classifier

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env to set USE_MOCK=false when you want the real HuggingFace model
```

### 3. Run the API

```bash
# Mock mode (no internet / model download needed)
USE_MOCK=true uvicorn app.main:app --reload

# Production mode (downloads DistilBERT on first run, ~260MB)
USE_MOCK=false uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### 4. Run the tests

```bash
USE_MOCK=true python -m pytest tests/ -v
```

---

## API endpoints

| Method | Path             | Description                          |
|--------|------------------|--------------------------------------|
| GET    | `/health`        | Service health + model status        |
| POST   | `/predict`       | Classify a single text               |
| POST   | `/predict/batch` | Classify up to 64 texts at once      |
| GET    | `/evaluate`      | Run evaluation on a test set         |
| GET    | `/labels`        | List supported labels                |
| GET    | `/docs`          | Interactive Swagger UI               |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely love this product!"}'
```

```json
{
  "text": "I absolutely love this product!",
  "label": "positive",
  "confidence": 0.998,
  "all_scores": {
    "positive": 0.998,
    "negative": 0.001,
    "neutral": 0.001
  },
  "model": "distilbert-base-uncased-finetuned-sst-2-english",
  "latency_ms": 42.3
}
```

---

## Switching to the real model

In `.env`, set:

```
USE_MOCK=false
MODEL_NAME=distilbert-base-uncased-finetuned-sst-2-english
```

The model (~260MB) downloads automatically from HuggingFace Hub on first run and is cached locally.

---

## Python concepts covered

| Concept | Where used |
|---------|-----------|
| Type hints | All files |
| Dataclasses | `DataConfig`, `ProcessedData`, `PredictionResult` |
| OOP & inheritance | `TextClassifier` → `MockTextClassifier` |
| List comprehensions & generators | `data_processor.py` |
| Pydantic BaseModel | Request/response schemas in `main.py` |
| FastAPI lifespan | Model loading on startup |
| pytest fixtures | `classifier`, `client`, `tmp_path` |
| NumPy array ops | Label encoding, accuracy calculation |
| Pandas DataFrames | CSV loading, cleaning, splitting |
| Context managers | File I/O, TestClient |
| Logging | All modules |
| Environment variables | `USE_MOCK`, `MODEL_NAME`, `PORT` |
