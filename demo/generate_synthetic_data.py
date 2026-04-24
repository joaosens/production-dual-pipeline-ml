from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.config import API_INPUT_JSON, DATA_DIR, SELENIUM_INPUT_CSV, ensure_project_dirs


HIGHWAYS = [
    "rodovia dos imigrantes",
    "rodovia anchieta",
    "rodovia dos bandeirantes",
    "doutor manoel hyppolito rego caraguatatuba_126",
]


def build_vehicle_rows() -> list[dict]:
    rows: list[dict] = []
    event_id = 18000
    for step in range(34):
        for highway_idx, highway in enumerate(HIGHWAYS):
            base_line = 42 + highway_idx * 7
            line = base_line + ((step % 6) - 2)
            seasonal = round(7 * math.sin(step / 3 + highway_idx))
            drift = (step % 4) - 1
            noise = ((step * 5 + highway_idx * 3) % 9) - 4
            count = max(1, int(line + seasonal + drift + noise))
            rows.append(
                {
                    "id_market": event_id,
                    "highway": highway,
                    "count": count,
                    "line": int(line),
                    "over": int(count > line),
                }
            )
            event_id += 1
    return rows


def build_api_payload(rows: list[dict]) -> dict:
    start = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    items = []
    for idx, row in enumerate(rows):
        market_id = 42000 + idx
        opens_at = start + timedelta(minutes=5 * idx)
        resolved_at = opens_at + timedelta(minutes=5)
        p_over = min(max(0.50 + ((row["count"] - row["line"]) / 70), 0.35), 0.65)
        p_under = 1.0 - p_over
        over_selection_id = market_id * 10 + 1
        under_selection_id = market_id * 10 + 2
        result_id = over_selection_id if row["over"] else under_selection_id
        items.append(
            {
                "id": market_id,
                "title": "Rodovia (5 minutos): quantos carros?",
                "opensAt": opens_at.isoformat(),
                "closesAt": resolved_at.isoformat(),
                "resolvedAt": resolved_at.isoformat(),
                "description": f"Mercado sintetico para {row['highway']}",
                "metadata": {"highway": row["highway"]},
                "resultSelectionId": result_id,
                "selections": [
                    {
                        "id": over_selection_id,
                        "label": f"Mais de {row['line']}",
                        "impliedProb": round(p_over, 4),
                    },
                    {
                        "id": under_selection_id,
                        "label": f"Menos de {row['line']}",
                        "impliedProb": round(p_under, 4),
                    },
                ],
            }
        )
    return {"data": {"items": items, "totalItems": len(items)}}


def main() -> None:
    ensure_project_dirs()
    rows = build_vehicle_rows()
    pd.DataFrame(rows).to_csv(SELENIUM_INPUT_CSV, index=False)
    API_INPUT_JSON.write_text(
        json.dumps(build_api_payload(rows), indent=2),
        encoding="utf-8",
    )
    (DATA_DIR / "README.md").write_text(
        "Synthetic offline fixtures used by both pipelines.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
