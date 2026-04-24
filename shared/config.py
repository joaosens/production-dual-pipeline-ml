from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

SELENIUM_INPUT_CSV = DATA_DIR / "synthetic_selenium_markets.csv"
API_INPUT_JSON = DATA_DIR / "synthetic_api_markets.json"

SELENIUM_OUTPUT_DIR = PROJECT_ROOT / "selenium_pipeline" / "outputs"
API_OUTPUT_DIR = PROJECT_ROOT / "api_pipeline" / "outputs"

SELENIUM_MODEL_PATH = SELENIUM_OUTPUT_DIR / "vehicle_predictor.pkl"
API_MODEL_PATH = API_OUTPUT_DIR / "api_vehicle_predictor.pkl"

STANDARD_OUTPUT_COLUMNS = [
    "pipeline",
    "source",
    "event_id",
    "highway",
    "line",
    "target_over",
    "prob_over",
    "prob_under",
    "decision",
]


def ensure_project_dirs() -> None:
    for path in (DATA_DIR, SELENIUM_OUTPUT_DIR, API_OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
