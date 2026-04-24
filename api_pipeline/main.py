from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api_pipeline.src.features_models import build_features, save_model, train_model
from api_pipeline.src.mock_api import load_mocked_api_markets
from shared.config import API_MODEL_PATH, API_OUTPUT_DIR, ensure_project_dirs
from shared.preprocessing import standardize_api_input
from shared.utils import compact_metrics, write_json


def run_pipeline(input_path: str | Path | None = None) -> dict[str, Any]:
    ensure_project_dirs()
    raw_df = load_mocked_api_markets(input_path) if input_path else load_mocked_api_markets()
    standardized = standardize_api_input(raw_df)
    feature_df = build_features(raw_df)
    training = train_model(feature_df)
    model_path = save_model(training, API_MODEL_PATH)

    predictions = training.backtest.tail(20).copy()
    predictions["pipeline"] = "api"
    predictions["source"] = "mocked_api_json"
    predictions["event_id"] = predictions["id"]
    predictions["target_over"] = predictions["over"].astype(int)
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

    standardized_path = API_OUTPUT_DIR / "standardized_input.csv"
    predictions_path = API_OUTPUT_DIR / "predictions_sample.csv"
    metrics_path = API_OUTPUT_DIR / "metrics.json"
    standardized.to_csv(standardized_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    write_json(compact_metrics(training.metrics), metrics_path)

    return {
        "pipeline": "api",
        "input_rows": int(len(raw_df)),
        "feature_rows": int(len(feature_df)),
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "metrics": compact_metrics(training.metrics),
    }


if __name__ == "__main__":
    print(run_pipeline())
