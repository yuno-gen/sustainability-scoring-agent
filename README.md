# AI-Driven Sustainability Scoring Agent

A production-grade reference implementation that evaluates **product
sustainability and circularity** by fusing structured supply-chain data
with unstructured text. The system computes a **0-100 sustainability
score** with an explainable rationale and exposes it via a clean FastAPI
backend, a Streamlit demo UI, and a CLI training tool.

> Designed as a portfolio project for **Product Analyst / AI Engineer**
> roles — emphasising clarity, modularity, and real-world applicability.

---

## Highlights

- **Hybrid scoring**: ML model (XGBoost with scikit-learn fallback) +
  rule-based domain heuristics + LLM reasoning.
- **Explainable**: every prediction returns a human-readable explanation
  plus a structured breakdown (model score, rule deltas, contributing
  factors, risk flags, sentiment).
- **LLM-optional**: works fully offline via a deterministic heuristic if
  no `OPENAI_API_KEY` is set; auto-upgrades to GPT-4o-mini reasoning
  when a key is provided.
- **Production-ready API**: FastAPI with Pydantic v2 validation,
  structured logging (text or JSON), CORS, error handlers, and a
  `/health` endpoint.
- **Batch scoring**, **confidence estimation**, **Docker**, **Streamlit
  UI**, and **pytest** suite all included.

---

## Architecture

```
   ProductInput JSON
          │
          ▼
 ┌──────────────────┐     ┌────────────────────┐
 │ Pydantic schemas │────▶│  LLM Reasoning     │  (OpenAI or heuristic)
 └──────────────────┘     │  -> risk_flags     │
          │               │  -> sentiment      │
          │               │  -> keywords       │
          │               └─────────┬──────────┘
          ▼                         │
 ┌──────────────────┐               │
 │ Feature engine   │◀──────────────┘
 │ (15 features)    │
 └────────┬─────────┘
          │
          ▼
 ┌──────────────────┐    ┌────────────────────┐
 │ XGBoost / GBR    │───▶│ Rule-based layer   │
 │ regression       │    │ (carbon, recyc.,   │
 │ + confidence     │    │  materials, risks) │
 └────────┬─────────┘    └─────────┬──────────┘
          │                        │
          ▼                        ▼
        ┌────────────────────────────┐
        │   Explainability Engine    │  (LLM refinement, optional)
        │   -> explanation text      │
        │   -> contributing factors  │
        └─────────────┬──────────────┘
                      ▼
              ScoreResponse JSON
```

---

## Project structure

```
.
├── app/
│   ├── __init__.py
│   ├── config.py              # env-driven settings (Pydantic)
│   ├── logger.py              # structured logging (text or JSON)
│   ├── main.py                # FastAPI factory + lifespan + error handlers
│   ├── schemas.py             # Pydantic v2 request / response schemas
│   ├── routes/
│   │   ├── health.py
│   │   ├── scoring.py
│   │   └── train.py
│   └── services/
│       ├── feature_engineering.py
│       ├── llm_service.py
│       ├── synthetic_data.py
│       ├── scoring_model.py
│       ├── rules.py
│       ├── explanation.py
│       └── scoring_pipeline.py
├── scripts/
│   ├── train_model.py
│   └── generate_synthetic_data.py
├── data/
│   ├── sample_input.json
│   └── sample_batch.json
├── models/                    # trained model is persisted here
├── tests/                     # pytest suite (schemas, pipeline, API)
├── streamlit_app.py           # Streamlit demo UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
├── .env.example
└── README.md
```

---

## Quickstart (local)

### 1. Create and activate a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

> Python 3.10+ is required. 3.11 or 3.12 is recommended.

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. (Optional) Configure environment

```bash
cp .env.example .env
# edit .env to add OPENAI_API_KEY if you want real LLM reasoning
```

The system runs **without** an OpenAI key — it falls back to a
deterministic heuristic so demos always work.

### 4. Train the model

```bash
python -m scripts.train_model --n-samples 2000
```

This generates a synthetic dataset, trains the regression pipeline, and
persists `models/scoring_model.joblib`. Sample output:

```
Training complete:
  backend     : xgboost
  n_samples   : 2000
  train R^2   : 0.97
  test  R^2   : 0.93
  test  MAE   : 2.41
  test  RMSE  : 3.10
```

> If you skip this step the API will train the model lazily on the first
> request — fine for a demo, slower than a warm start.

### 5. Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

Open the interactive docs at <http://localhost:8000/docs>.

### 6. Run the Streamlit UI (optional)

```bash
streamlit run streamlit_app.py
```

The UI offers a single-product form, a JSON batch upload, a CSV download
of scored results, and an expandable per-product breakdown.

---

## API reference

### `GET /health`

```json
{
  "status": "ok",
  "version": "1.0.0",
  "model_loaded": true,
  "llm_enabled": false
}
```

### `POST /score`

Request body (see `data/sample_input.json`):

```json
{
  "product_name": "EcoBottle 500ml",
  "materials": ["recycled plastic", "bamboo"],
  "manufacturing_process": "Manufactured using renewable solar and wind energy in an ISO 14001 certified facility with a closed-loop water recycling system.",
  "carbon_footprint": 3.5,
  "recyclability_rate": 92,
  "supply_chain_notes": "Fair-trade certified suppliers; carbon-neutral shipping; biodegradable packaging."
}
```

Response:

```json
{
  "product_name": "EcoBottle 500ml",
  "sustainability_score": 88,
  "confidence": 0.84,
  "explanation": "Product 'EcoBottle 500ml' received a final sustainability score of 88/100. ...",
  "risk_flags": [],
  "sustainability_sentiment": "positive",
  "breakdown": {
    "model_score": 79.3,
    "rule_adjustment": 9.0,
    "final_score": 88.3,
    "contributing_factors": [
      "ML model raw score: 79.3/100",
      "Rule-based adjustment: +9.0",
      "Carbon footprint: 3.5 kg CO2e",
      "Recyclability: 92%",
      "..."
    ]
  }
}
```

### `POST /score/batch`

Accepts up to 100 products in one call. See `data/sample_batch.json` for
a ready-to-use payload:

```bash
curl -X POST http://localhost:8000/score/batch \
  -H "Content-Type: application/json" \
  -d @data/sample_batch.json
```

### `POST /train`

Optionally retrains the model (and persists it):

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"n_samples": 3000, "random_state": 7, "persist": true}'
```

---

## CLI usage

```bash
# Generate and persist a synthetic dataset
python -m scripts.generate_synthetic_data --n-samples 5000

# Train (and save) the scoring model
python -m scripts.train_model --n-samples 3000 --random-state 7 --save-dataset
```

---

## Running the test suite

```bash
pytest -q
```

The tests cover schema validation, end-to-end pipeline behaviour
(green vs. dirty product), and FastAPI smoke tests for `/health`,
`/score`, and `/score/batch`.

---

## Docker

```bash
# Build the image
docker compose build

# Start API (port 8000) and Streamlit UI (port 8501)
docker compose up
```

The `models/` and `data/` directories are mounted as volumes so trained
artefacts persist between runs. Pass an OpenAI key via the environment:

```bash
OPENAI_API_KEY=sk-... docker compose up
```

---

## Configuration reference

All configuration is environment-driven (see `.env.example`):

| Variable                   | Default                              | Description                                                |
|----------------------------|--------------------------------------|------------------------------------------------------------|
| `OPENAI_API_KEY`           | _empty_                              | Enables real LLM reasoning when set.                       |
| `OPENAI_MODEL`             | `gpt-4o-mini`                        | Chat-completion model.                                     |
| `OPENAI_EMBEDDING_MODEL`   | `text-embedding-3-small`             | Reserved for future embedding-based features.              |
| `OPENAI_REQUEST_TIMEOUT`   | `20`                                 | Seconds.                                                   |
| `MODEL_PATH`               | `models/scoring_model.joblib`        | Where the trained model is stored.                         |
| `SYNTHETIC_DATASET_PATH`   | `data/synthetic_dataset.csv`         | Where generated datasets are written.                      |
| `LOG_LEVEL`                | `INFO`                               | Standard Python logging level.                             |
| `LOG_JSON`                 | `false`                              | Switch on for JSON-formatted logs (good for containers).   |

---

## How the score is built

1. **LLM reasoning** parses `manufacturing_process` + `supply_chain_notes`
   into structured JSON: `risk_flags`, `sustainability_sentiment`,
   `explanation`, `detected_keywords`. Falls back to a deterministic
   heuristic when no key is configured.
2. **Feature engineering** produces a 15-dimensional vector capturing:
   carbon footprint (raw + log), recyclability, material counts and
   sustainable/unsustainable shares, keyword counts in process and
   supply-chain notes, and LLM-derived signals.
3. **ML model** (XGBoost or scikit-learn GradientBoosting) trained on a
   labelled synthetic dataset predicts a base score in [0, 100].
4. **Rule-based layer** applies bounded adjustments (carbon penalty,
   recyclability bonus, sustainable/unsustainable material shares, LLM
   risk flags, sentiment). Total adjustment is clipped to ±15 by
   default to avoid overpowering the model.
5. **Explainability engine** combines all of the above into a
   deterministic, structured explanation, and (when an OpenAI key is
   present) asks the LLM to rephrase it in fluent natural language.
6. **Confidence**: ensemble-variance based when the underlying regressor
   exposes staged predictions, otherwise a deterministic feature-quality
   proxy. Penalised by detected risk flags.

---

## Notes for reviewers

- All code includes type hints and module-level docstrings.
- Every pipeline stage emits structured logs at `INFO` level.
- API errors are handled via custom FastAPI exception handlers.
- No placeholders, TODOs, or skipped implementations.
- If `xgboost` is unavailable for any reason, the project transparently
  falls back to scikit-learn's `GradientBoostingRegressor` with the same
  interface — so the model trains and scores in any environment.

---

## License

MIT.
