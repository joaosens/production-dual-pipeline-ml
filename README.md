# ML Vehicle Forecasting Pipelines

## Overview
This repository demonstrates a production‑ready machine‑learning solution that forecasts vehicle counts on highways. Two independent ingestion strategies are provided:
* **Selenium pipeline** – mimics a web‑scraping workflow.
* **API pipeline** – mimics a REST‑API data source.
Both pipelines converge on a shared preprocessing, feature engineering and model training stack, delivering comparable predictions while keeping the modeling layer identical and fully reproducible offline.

## Tech Stack
- **Language**: Python 3.11
- **Data handling**: pandas, NumPy
- **Modeling**: scikit‑learn (GradientBoostingClassifier, CalibratedClassifierCV)
- **Persistence**: pickle for model artefacts, SQLAlchemy for optional DB writes
- **Containerisation**: Docker & Docker‑Compose
- **Utilities**: unidecode, regex, pathlib, logging

## Architecture & Key Components
```
project_root/
├─ api_pipeline/
│   ├─ main.py            # orchestrates API workflow
│   └─ src/
│       ├─ mock_api.py    # loads synthetic API payload
│       └─ features_models.py  # feature list, training, thresholds
├─ selenium_pipeline/
│   ├─ main.py            # orchestrates Selenium workflow
│   └─ src/
│       ├─ mock_scraper.py   # loads synthetic CSV
│       ├─ camera_identity.py # highway name cleaning & km extraction
│       └─ pipeline/
│           ├─ feature_pipeline.py  # engineering, validation, diagnostics
│           └─ model_pipeline.py    # train, calibrate, save predictor
├─ shared/
│   ├─ config.py          # paths, constants, ensure dirs
│   ├─ preprocessing.py   # standardize inputs for both pipelines
│   └─ utils.py           # JSON helpers, metric compacting
├─ demo/
│   ├─ generate_synthetic_data.py  # creates CSV & JSON mock data
│   └─ run_example.py    # executes both pipelines and prints results
└─ docker-compose.yml    # two services exposing each pipeline on separate ports
```
* **Data Ingestion** – each pipeline reads from a deterministic synthetic source (CSV for Selenium, JSON for API). The `shared.preprocessing` module normalises columns so downstream code sees a unified schema.
* **Feature Engineering** – Selenium uses `feature_pipeline.py` to create lag, rolling, gap and statistical features; API relies on a predefined `FEATURE_COLUMNS` list derived from historic market attributes.
* **Model Training** – Both pipelines train a `GradientBoostingClassifier`. The Selenium pipeline also calibrates probabilities with `CalibratedClassifierCV`. Model artefacts are persisted under `outputs/`.
* **Prediction & Output** – After training, each pipeline produces a tail slice of predictions, enriches with probabilities, decision logic and writes a JSON file via `shared.utils.write_json`.
* **Dockerisation** – `docker-compose.yml` builds a single image (project root) and runs each pipeline in its own container, exposing a simple HTTP port (currently unused but ready for future API extension).

## Quick Setup
1. **Clone & enter repository**
   ```bash
   git clone https://github.com/yourorg/production-dual-pipeline-ml.git
   cd production-dual-pipeline-ml
   ```
2. **Install dependencies** (Python 3.11+ recommended)
   ```bash
   pip install -r requirements.txt
   ```
3. **Generate synthetic data** (optional – the repo ships ready‑to‑use files)
   ```bash
   python demo/generate_synthetic_data.py
   ```
4. **Run the example locally**
   ```bash
   python demo/run_example.py
   ```
   The script prints a combined JSON payload with predictions from both pipelines.
5. **Run with Docker Compose**
   ```bash
   docker compose up --build
   ```
   Access the containers on ports `8001` (Selenium) and `8002` (API) – they execute their respective `main.py` on start.

## Extending the Project
* Replace the mock data loaders with real Selenium scrapers or API clients.
* Plug a persistent PostgreSQL instance and enable the `load_data` / `validate_data` functions in `api_pipeline/src/boilerplate.py`.
* Swap the Gradient Boosting model for any scikit‑learn compatible estimator.
* Add CI/CD pipelines that build the Docker image, run unit tests and publish the model artefacts.

---
*All code is deliberately structured to separate concerns (ingestion ⇢ preprocessing ⇢ feature engineering ⇢ modeling ⇢ output), making it straightforward to replace any layer without affecting the others.*