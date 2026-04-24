from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api_pipeline.main import run_pipeline as run_api_pipeline
from selenium_pipeline.main import run_pipeline as run_selenium_pipeline
from shared.config import ensure_project_dirs
from shared.utils import to_jsonable


def main() -> None:
    ensure_project_dirs()
    results = {
        "selenium_pipeline": run_selenium_pipeline(),
        "api_pipeline": run_api_pipeline(),
    }
    print(json.dumps(to_jsonable(results), indent=2))


if __name__ == "__main__":
    main()
