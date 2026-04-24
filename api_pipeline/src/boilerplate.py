from __future__ import annotations

import pandas as pd
from sqlalchemy import text


def clean_dataset(dataset_raw: dict) -> pd.DataFrame:
    df = pd.DataFrame(dataset_raw)
    df = df.drop_duplicates(keep="last")
    return df.sort_values("id").reset_index(drop=True)


def load_data(df: pd.DataFrame, engine) -> None:
    for column in ("probability", "prob_over_market", "prob_under_market"):
        if column not in df.columns:
            df[column] = None
    records = df.to_dict(orient="records")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO api_highways(
                    id, opens_at, resolved_at, highway, line, over, probability,
                    prob_over_market, prob_under_market
                )
                VALUES(
                    :id, :opens_at, :resolved_at, :highway, :line, :over, :probability,
                    :prob_over_market, :prob_under_market
                )
                """
            ),
            records,
        )


def validate_data(engine) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM api_highways ORDER BY id DESC LIMIT 100", con=engine)
