from __future__ import annotations

import pandas as pd

from selenium_pipeline.src.camera_identity import CARAGUATATUBA_HIGHWAY

REGIME_THRESHOLD = 17111
MIN_PREDICTION_HISTORY = 5

MODEL_FEATURE_COLUMNS = [
    "line",
    "lag1",
    "lag2",
    "roll3",
    "roll5",
    "diff1",
    "diff2",
    "gap_lag1",
    "gap_roll3",
    "pressure",
    "z_score",
    "std3",
    "std5",
    "trend_up",
    "trend_down",
    "big_drop",
    "big_rise",
    "time_in_highway",
]


def _validate_input_columns(df: pd.DataFrame) -> None:
    required_columns = {"id_market", "highway", "count", "line"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")


def _drop_unseparated_caraguatatuba(df: pd.DataFrame) -> pd.DataFrame:
    highway_series = df["highway"].astype(str).str.strip().str.lower()
    mask_plain_caraguatatuba = highway_series.eq(CARAGUATATUBA_HIGHWAY)
    return df.loc[~mask_plain_caraguatatuba].copy()


def _print_diagnostics(df: pd.DataFrame) -> None:
    print("\n=== EDGE TESTS ===")
    print("OVER:",  df[df["over"] == 1]["over"].count() / len(df))
    print("UNDER:", df[df["over"] == 0]["over"].count() / len(df))
    print("HIGHWAYS OVER/UNDER:", 
    df.groupby("highway").agg({
    "over": "mean",
    "gap_lag1": "mean",}))
    print("BIG DROP:", df[df["big_drop"] == 1]["over"].mean())
    print("BIG RISE:", df[df["big_rise"] == 1]["over"].mean())
    print("GAP NEG:", df[df["gap_lag1"] < -10]["over"].mean())
    print("ROLL < LINE:", df[df["roll3"] < df["line"]]["over"].mean())

    print("\n=== SAMPLE SIZE ===")
    print("BIG DROP N:", len(df[df["big_drop"] == 1]))
    print("BIG RISE N:", len(df[df["big_rise"] == 1]))
    print("GAP NEG N:", len(df[df["gap_lag1"] < -10]))
    print("ROLL < LINE N:", len(df[df["roll3"] < df["line"]]))

    print("\n=== BASELINE ===")
    print("BASELINE ACC:", (df["pred"] == df["over"]).mean())

    print("\n=== ADVANCED TESTS ===")
    print("roll3 < line - 5:", df[df["roll3"] < df["line"] - 5]["over"].mean())
    print("roll3 < line - 10:", df[df["roll3"] < df["line"] - 10]["over"].mean())
    print(
        "roll3 < line & std3 < 10:",
        df[(df["roll3"] < df["line"]) & (df["std3"] < 10)]["over"].mean(),
    )


def engineer_feature_frame(
    df: pd.DataFrame,
    *,
    emit_diagnostics: bool = False,
) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column) for column in df.columns]
    _validate_input_columns(df)
    duplicate_key = "id" if "id" in df.columns else "id_market"
    df = df.drop_duplicates(subset=duplicate_key, keep="last").reset_index(drop=True)
    df = _drop_unseparated_caraguatatuba(df).reset_index(drop=True)

    df = df.sort_values(["highway", "id_market"]).reset_index(drop=True)
    counts_by_highway = df.groupby("highway")["count"]

    df["lag1"] = counts_by_highway.shift(1)
    df["lag2"] = counts_by_highway.shift(2)

    df["roll3"] = counts_by_highway.transform(
        lambda values: values.shift(1).rolling(3).mean()
    )
    df["roll5"] = counts_by_highway.transform(
        lambda values: values.shift(1).rolling(5).mean()
    )

    # Shifted diffs avoid leaking the target row into the predictors.
    df["diff1"] = counts_by_highway.shift(1) - counts_by_highway.shift(2)
    df["diff2"] = counts_by_highway.shift(1) - counts_by_highway.shift(3)

    df["gap_lag1"] = df["lag1"] - df["line"]
    df["gap_roll3"] = df["roll3"] - df["line"]

    df["std3"] = counts_by_highway.transform(
        lambda values: values.shift(1).rolling(3).std()
    )
    df["std5"] = counts_by_highway.transform(
        lambda values: values.shift(1).rolling(5).std()
    )

    safe_line = df["line"].clip(lower=1)
    df["pressure"] = (df["roll3"] - df["line"]) / safe_line
    df["std3"] = df["std3"].clip(lower=1)
    df["z_score"] = (df["roll3"] - df["line"]) / df["std3"]

    df["trend_up"] = (df["diff1"] > 0).astype(int)
    df["trend_down"] = (df["diff1"] < 0).astype(int)
    df["big_drop"] = (df["diff1"] < -5).astype(int)
    df["big_rise"] = (df["diff1"] > 5).astype(int)

    df["regime"] = (df["id_market"] > REGIME_THRESHOLD).astype(int)

    df["new_highway"] = (df["highway"] != df["highway"].shift(1)).astype(int)
    cols_reset = ["lag1", "lag2", "roll3", "roll5", "diff1", "diff2"]
    df.loc[df["new_highway"] == 1, cols_reset] = None

    df["time_in_highway"] = df.groupby("highway").cumcount()
    df = df.dropna().reset_index(drop=True)
    df["pred"] = (df["lag1"] < df["line"]).astype(int)

    if emit_diagnostics:
        _print_diagnostics(df)

    return df.sort_values("id_market").reset_index(drop=True)


def load_feature_frame_from_db(db, *, emit_diagnostics: bool = True) -> pd.DataFrame:
    raw_df = pd.read_sql("highways", db)
    return engineer_feature_frame(raw_df, emit_diagnostics=emit_diagnostics)

def build_live_feature_row(
    highway: str,
    recent_counts: list[int],
    line: int,
    *,
    id_market: int | None = None,
    history_length: int = 0,
) -> pd.Series:
    if not recent_counts:
        raise ValueError("Need at least one recent count to build features")

    actual_history_length = int(history_length) if history_length else len(recent_counts)
    padded_counts = list(recent_counts)
    if len(padded_counts) < MIN_PREDICTION_HISTORY:
        padding = [int(padded_counts[0])] * (MIN_PREDICTION_HISTORY - len(padded_counts))
        padded_counts = padding + padded_counts

    records = [
        {
            "id_market": offset,
            "highway": highway,
            "count": int(count),
            "line": int(line),
        }
        for offset, count in enumerate(padded_counts)
    ]
    records.append(
        {
            "id_market": len(padded_counts),
            "highway": highway,
            "count": int(padded_counts[-1]),
            "line": int(line),
        }
    )

    engineered = engineer_feature_frame(pd.DataFrame(records), emit_diagnostics=False)
    if engineered.empty:
        raise ValueError("Unable to build prediction features from the provided history")

    row = engineered.iloc[-1].copy()
    if id_market is not None:
        row["id_market"] = int(id_market)
        row["regime"] = int(int(id_market) > REGIME_THRESHOLD)
    row["time_in_highway"] = actual_history_length
    return row
