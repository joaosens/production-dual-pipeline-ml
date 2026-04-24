from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.config import SELENIUM_INPUT_CSV


class MockSeleniumScraper:
    """Offline stand-in for the Selenium ingestion layer."""

    def __init__(self, input_path: str | Path = SELENIUM_INPUT_CSV):
        self.input_path = Path(input_path)

    def fetch_market(self) -> pd.DataFrame:
        df = pd.read_csv(self.input_path)
        required = {"id_market", "highway", "count", "line", "over"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing mocked Selenium columns: {sorted(missing)}")
        return df.sort_values("id_market").reset_index(drop=True)


def load_mocked_selenium_data(input_path: str | Path = SELENIUM_INPUT_CSV) -> pd.DataFrame:
    return MockSeleniumScraper(input_path).fetch_market()
