from __future__ import annotations

import pandas as pd


def standardize_selenium_input(df: pd.DataFrame) -> pd.DataFrame:
    standardized = df.copy()
    standardized["pipeline"] = "selenium"
    standardized["source"] = "mocked_selenium_csv"
    standardized["event_id"] = standardized["id_market"].astype(int)
    standardized["target_over"] = standardized["over"].astype(int)
    return standardized[
        ["pipeline", "source", "event_id", "highway", "line", "count", "target_over"]
    ]


def standardize_api_input(df: pd.DataFrame) -> pd.DataFrame:
    standardized = df.copy()
    standardized["pipeline"] = "api"
    standardized["source"] = "mocked_api_json"
    standardized["event_id"] = standardized["id"].astype(int)
    standardized["target_over"] = standardized["over"].astype(int)
    return standardized[
        [
            "pipeline",
            "source",
            "event_id",
            "opens_at",
            "resolved_at",
            "highway",
            "line",
            "probability",
            "target_over",
        ]
    ]
