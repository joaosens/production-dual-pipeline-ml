from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.config import SELENIUM_MODEL_PATH, SELENIUM_OUTPUT_DIR, ensure_project_dirs
from shared.preprocessing import standardize_selenium_input
from shared.utils import compact_metrics, write_json
from selenium_pipeline.src.mock_scraper import load_mocked_selenium_data
from selenium_pipeline.src.pipeline.model_pipeline import MODEL_FEATURE_COLUMNS, train_and_save_predictor


def run_pipeline(input_path: str | Path | None = None) -> dict[str, Any]:
    ensure_project_dirs()
    raw_df = load_mocked_selenium_data(input_path) if input_path else load_mocked_selenium_data()
    standardized = standardize_selenium_input(raw_df)
    predictor, model_path, metrics = train_and_save_predictor(
        raw_df=raw_df,
        model_path=SELENIUM_MODEL_PATH,
        emit_diagnostics=False,
    )

    predictions = predictor.feature_df.tail(20).copy()
    probabilities = predictor.model.predict_proba(predictions[MODEL_FEATURE_COLUMNS])[:, 1]
    predictions["pipeline"] = "selenium"
    predictions["source"] = "mocked_selenium_csv"
    predictions["event_id"] = predictions["id_market"]
    predictions["target_over"] = predictions["over"].astype(int)
    predictions["prob_over"] = probabilities
    predictions["prob_under"] = 1.0 - predictions["prob_over"]
    predictions["decision"] = "BACKTEST_SAMPLE"
    predictions = predictions[
        [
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
    ]

    standardized_path = SELENIUM_OUTPUT_DIR / "standardized_input.csv"
    predictions_path = SELENIUM_OUTPUT_DIR / "predictions_sample.csv"
    metrics_path = SELENIUM_OUTPUT_DIR / "metrics.json"
    standardized.to_csv(standardized_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    write_json(compact_metrics(metrics), metrics_path)

    return {
        "pipeline": "selenium",
        "input_rows": int(len(raw_df)),
        "feature_rows": int(metrics["feature_rows"]),
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "metrics": compact_metrics(metrics),
    }


if __name__ == "__main__":
    print(run_pipeline())
