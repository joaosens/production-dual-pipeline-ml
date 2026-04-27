![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Selenium](https://img.shields.io/badge/-selenium-%43B02A?style=for-the-badge&logo=selenium&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-d71f00?style=for-the-badge&logo=sqlalchemy&logoColor=white)
![Postgres](https://img.shields.io/badge/postgres-%23316192.svg?style=for-the-badge&logo=postgresql&logoColor=white)

# ML Vehicle Forecasting Pipelines

A machine learning project for highway vehicle counting forecasts, organized as a unified portfolio repository. This project compares two distinct data ingestion strategies while maintaining a consistent and offline-executable modeling pipeline.

- `selenium_pipeline`: Simulates a workflow originally based on Selenium-based web scraping.
- `api_pipeline`: Simulates a workflow originally based on REST API integration.

The primary objective of this repository is to demonstrate software engineering applied to ML: modularization, secure sample data, standardized interfaces, separation of concerns between ingestion and modeling, and local reproducibility.

## Key Features

- Two independent pipelines sharing a common public interface: `run_pipeline()`.
- Versionable synthetic data located in `data/`.
- Zero external calls during execution (no real-world dependencies).
- No credentials, `.env` files, actual Selenium drivers, browsers, or live APIs required.
- Standardized outputs in CSV/JSON formats.
- Centralized configuration via `shared/config.py`.

## Repository Structure

```text
ml-project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── synthetic_selenium_markets.csv
│   ├── synthetic_api_markets.json
│   └── README.md
├── selenium_pipeline/
│   ├── src/
│   │   ├── camera_identity.py
│   │   ├── mock_scraper.py
│   │   └── pipeline/
│   │       ├── feature_pipeline.py
│   │       └── model_pipeline.py
│   ├── outputs/
│   └── main.py
├── api_pipeline/
│   ├── src/
│   │   ├── boilerplate.py
│   │   ├── features_models.py
│   │   └── mock_api.py
│   ├── outputs/
│   └── main.py
├── shared/
│   ├── config.py
│   ├── preprocessing.py
│   └── utils.py
└── demo/
    ├── generate_synthetic_data.py
    └── run_example.py
```

# Ingestion Approaches

## Selenium Pipeline

Represents a scraping-based workflow. In production, this typically relies on browsers, element selectors, dynamic HTML, and page stability. For portfolio and security purposes, the external layer has been replaced by MockSeleniumScraper, which processes data/synthetic_selenium_markets.csv. The pipeline preserves the historical feature engineering per highway and the classifier training with decision thresholds.

## API Pipeline

Represents an API-based integration workflow. In production, this typically depends on authentication, pagination, market status, and JSON payloads. To facilitate offline execution, the external layer has been replaced by mock_api.py, which consumes data/synthetic_api_markets.json in a format mimicking an actual API response. The pipeline preserves temporal, probabilistic, and historical feature construction, followed by training, backtesting, and decision generation.

# ML Pipeline Workflow
Both flows adhere to a unified architectural standard:

Mocked offline ingestion.
Schema standardization.
Historical feature engineering.
Training with `GradientBoostingClassifier`.
Metric calculation.
Export of models, metrics, and prediction samples.

Outputs follow a common schema:
`pipeline, source, event_id, highway, line, target_over, prob_over, prob_under, decision`

# Execution
Initialize your virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To regenerate synthetic data:
```bash
python demo/generate_synthetic_data.py
```

To execute both pipelines:
```bash
python demo/run_example.py
```

Individual execution is also supported:

```bash
python selenium_pipeline/main.py
python api_pipeline/main.py
```

# Outputs

Each pipeline generates the following files in its respective `outputs/` directory:

`standardized_input.csv`: Standardized input data.
`predictions_sample.csv`: Prediction samples with a common schema.
`metrics.json`: Primary training/backtest metrics.
`*.pkl`: Locally trained model.

# Comparison of Approaches

```text
| Criterion | Selenium | API |
| :--- | :--- | :--- |
| **Source** | Web page/Rendering | Structured payload |
| **Robustness** | Sensitive to visual changes | Stable (given API contract) |
| **Operational Complexity** | Browsers, drivers, waits, selectors | Auth, pagination, rate limits |
| **Latency** | Generally higher | Generally lower |
| **Data Quality** | May require additional parsing | Typically structured |
| **Implementation** | Mock CSV offline | Mock JSON offline |
```

# Tech Stack

Python
PostgreSQL
pandas
NumPy
scikit-learn
selenium
SQLAlchemy (retained for legacy compatibility)

# Security Notice

This repository does not perform actual web scraping, make live API calls, or contain credentials. The data in data/ is synthetic and exists solely to demonstrate the architecture and facilitate reproducible local execution.
