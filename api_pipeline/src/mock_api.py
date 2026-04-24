from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from shared.config import API_INPUT_JSON


def load_mocked_api_markets(input_path: str | Path = API_INPUT_JSON) -> pd.DataFrame:
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    items = payload.get("data", {}).get("items", [])
    records: list[dict[str, Any]] = []

    for market in items:
        selections = market.get("selections") or []
        if len(selections) < 2:
            continue

        over_selection = selections[0]
        under_selection = selections[1]
        result = market.get("resultSelectionId")
        if result == over_selection.get("id"):
            over = 1
            probability = float(over_selection["impliedProb"])
        elif result == under_selection.get("id"):
            over = 0
            probability = float(under_selection["impliedProb"])
        else:
            continue

        records.append(
            {
                "id": int(market["id"]),
                "opens_at": pd.to_datetime(market["opensAt"], errors="coerce"),
                "resolved_at": pd.to_datetime(
                    market.get("resolvedAt") or market.get("closesAt"),
                    errors="coerce",
                ),
                "highway": str(market.get("metadata", {}).get("highway")),
                "line": int(over_selection["label"].replace("Mais de ", "")),
                "over": over,
                "probability": probability,
                "prob_over_market": float(over_selection["impliedProb"]),
                "prob_under_market": float(under_selection["impliedProb"]),
            }
        )

    if not records:
        raise ValueError("No mocked API markets were loaded")
    return pd.DataFrame(records).sort_values("id").reset_index(drop=True)
