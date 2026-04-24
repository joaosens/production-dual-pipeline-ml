from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import logging
import pickle

import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from shared.config import API_MODEL_PATH

FEATURE_COLUMNS = [
    "line", "probability", "lag_over_1", "lag_over_2", "roll_over_3",
    "roll_over_5", "time_in_highway", "line_delta", "std_line_5",
    "z_score_line", "ema_line_5", "trend_up", "rsi_over", "rsi_line",
    "hour_sin", "hour_cos", "day_of_week", "duration_seconds", "is_weekend",
    "api_historical_acc", "api_is_uncertain",
]

MODEL_PATH = API_MODEL_PATH
OVER_CANDIDATES = np.linspace(0.50, 0.60, 11) # Candidates to decide Thresholds between 0.50 and 0.60
UNDER_CANDIDATES = np.linspace(0.50, 0.60, 11)
MIN_THRESHOLD_SAMPLES = 10
GREAT_FALLBACKS_SAMPLES = 10
MIN_FALLBACKS_SAMPLES = 4
GOOD_EDGE = 0.05
STRONG_EDGE = 0.09
STD_NO_BET_THRESHOLD = 10.0
STD_NO_BET_MULTIPLIER = 1.15
TOLERANCES = np.arange(0.01, 0.10)

REQUIRED_COLUMNS = [
    "id",
    "opens_at",
    "resolved_at",
    "highway",
    "line",
    "over",
    "probability",
]

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    model: Any
    metrics: dict[str, float]
    feature_columns: list[str]
    thresholds: dict[str, Any]
    backtest: pd.DataFrame


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    validate_columns(df)

    df["opens_at"] = pd.to_datetime(df["opens_at"], errors="coerce")
    df["resolved_at"] = pd.to_datetime(df["resolved_at"], errors="coerce")
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    df["over"] = pd.to_numeric(df["over"], errors="coerce")
    df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df["id"] = df["id"].astype(int)
    df["line"] = df["line"].astype(int)
    df["over"] = df["over"].astype(int)

    df = df.sort_values(["highway", "id"]).reset_index(drop=True)

    group = df.groupby("highway")
    grouped_over = group["over"]
    grouped_line = group["line"]

    # Features about results round historys (What happened previously)
    df["lag_over_1"] = grouped_over.shift(1)
    df["lag_over_2"] = grouped_over.shift(2)
    df["roll_over_3"] = grouped_over.transform(lambda x: x.shift(1).rolling(3).mean())
    df["roll_over_5"] = grouped_over.transform(lambda x: x.shift(1).rolling(5).mean())
    df["rsi_over"] = grouped_over.transform(lambda x: calculate_binary_rsi(x.shift(1)))
    df["highway_over_rate"] = grouped_over.transform(lambda x: x.shift(1).expanding().mean())
    df["time_in_highway"] = group.cumcount()

    # Features about line of market round historys
    df["line_delta"] = df["line"] - grouped_line.shift(1)
    df["lag_line_1"] = grouped_line.shift(1)
    df["lag_line_2"] = grouped_line.shift(2)
    df["roll_line_3"] = grouped_line.transform(lambda x: x.shift(1).rolling(3).mean())
    df["roll_line_5"] = grouped_line.transform(lambda x: x.shift(1).rolling(5).mean())
    df["std_line_3"] = grouped_line.transform(lambda x: x.shift(1).rolling(3).std())
    df["std_line_5"] = grouped_line.transform(lambda x: x.shift(1).rolling(5).std())
    df["z_score_line"] = (df["line"] - df["roll_line_5"]) / (df["std_line_5"] + 1e-9)
    df["ema_line_5"] = grouped_line.transform(lambda x: x.shift(1).ewm(span=5).mean())
    df["ema_line_10"] = grouped_line.transform(lambda x: x.shift(1).ewm(span=10).mean())
    df["trend_up"] = (df["ema_line_5"] > df["ema_line_10"]).astype(int)
    df["rsi_line"] = grouped_line.transform(lambda x: calculate_binary_rsi(x.shift(1)))

    # Features about time (Sazonality)
    df["hour"] = df["resolved_at"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * (df["hour"] / 24))
    df["hour_cos"] = np.cos(2 * np.pi * (df["hour"] / 24))
    df["day"] = df["resolved_at"].dt.day
    df["month"] = df["resolved_at"].dt.month
    df["year"] = df["resolved_at"].dt.year
    df["day_of_week"] = df["resolved_at"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["duration_seconds"] = (df["resolved_at"] - df["opens_at"]).dt.total_seconds()

    # For lags of days we're use group by highway again
    df["lag_day_1"] = group["day"].shift(1)
    df["lag_day_7"] = group["day"].shift(7)
    df["roll_week"] = group["day"].transform(lambda x: x.shift(1).rolling(7).mean())
    df["roll_month"] = group["day"].transform(lambda x: x.shift(1).rolling(30).mean())

    # API Doubt (Not sure about who gonna be winner)
    # If wanna predicts the actual doubt about actual market by previous day
    df["api_won"] = (df["probability"] >= 0.50).astype(int)
    df["api_is_uncertain"] = df["probability"].between(0.45, 0.55).astype(int)
    df["api_historical_acc"] = df.groupby("highway")["api_won"].transform(lambda x: x.shift(1).expanding().mean())

    return df.sort_values("id").dropna(subset=[*FEATURE_COLUMNS, "over"]).reset_index(drop=True)


def validate_columns(df: pd.DataFrame) -> None:
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            raise ValueError(f"Fault {column} in DataBase")


def calculate_binary_rsi(series, period=7):
    # Difference among results will be (1, -1 or 0)
    delta = series.diff()

    # Ganhos (When changes at Under to Over)
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    # Loses (When changes at Over to Under)
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    # Prevents division by Zero
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def train_model(feature_df: pd.DataFrame) -> TrainingResult:
    if len(feature_df) < 30:
        raise ValueError(f"Not enough feature rows to train safely: {len(feature_df)}")

    x = feature_df[FEATURE_COLUMNS]
    y = feature_df["over"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        shuffle=False,   # This alternative doesn't mix the datas, yet train is secure and linear
    )

    model = GradientBoostingClassifier(
        n_estimators=80,
        learning_rate=0.025,
        max_depth=2,
        random_state=42,
    )
    model.fit(x_train, y_train)

    train_prob = model.predict_proba(x_train)[:, 1] # Classificated probabilitys of Over in train
    test_prob = model.predict_proba(x_test)[:, 1] # Ensures all rows and selects second class of df['over'] means True, is over.
    thresholds = build_thresholds(
        train_df=feature_df.loc[x_train.index].copy(),  # Get only train data
        train_prob=train_prob,
    )
    backtest = backtest_decisions(
        train_df=feature_df.loc[x_train.index].copy(),
        test_df=feature_df.loc[x_test.index].copy(),
        model_prob=test_prob,
        thresholds=thresholds,
    )
    test_pred = (backtest["prob_over"] >= 0.5).astype(int) # Measures all scenarys where model hitted right
    bet_rows = backtest[backtest["decision"] != "NO BET"].copy() # Get only bets accepteds by filter decision
    if bet_rows.empty:
        bet_accuracy = 0.0
    else:
        bet_accuracy = float((bet_rows["predicted_over"] == bet_rows["over"]).mean())

    metrics = {
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_auc": float(roc_auc_score(y_test, test_prob)) if y_test.nunique() == 2 else 0.0,
        "bet_count": float(len(bet_rows)),
        "bet_rate": float(len(bet_rows) / len(backtest)) if len(backtest) else 0.0, # How much got bet flag?
        "bet_accuracy": bet_accuracy,  # How much model hit right at bets?
    }
    return TrainingResult(
        model=model,
        metrics=metrics,
        feature_columns=list(FEATURE_COLUMNS),
        thresholds=thresholds,
        backtest=backtest,
    )


def build_thresholds(train_df: pd.DataFrame, train_prob: np.ndarray) -> dict[str, Any]:
    threshold_df = train_df[["highway", "over"]].copy()
    threshold_df["prob_over"] = train_prob  # Creating a column to look probs that train model learned
    threshold_df["prob_under"] = 1.0 - train_prob

    thresholds: dict[str, Any] = {
        "global": {
            "over": find_threshold(threshold_df, "prob_over", target=1, candidates=OVER_CANDIDATES, min_rate=0.65, source="global"),
            "under": find_threshold(threshold_df, "prob_under", target=0, candidates=UNDER_CANDIDATES, min_rate=0.65, source="global"),
            "source": "global",  # Searching threshold of Global classes
        },
        "per_highway": {},
    }

    for highway, highway_df in threshold_df.groupby("highway"):
        thresholds["per_highway"][str(highway)] = {
            "over": find_threshold(highway_df, "prob_over", target=1, candidates=OVER_CANDIDATES, min_rate=0.70, source="highway"),
            "under": find_threshold(highway_df, "prob_under", target=0, candidates=UNDER_CANDIDATES, min_rate=0.70, source="highway"),
            "source": "highway", # Searching threshold of Highway classes
        }
    return thresholds


def find_threshold(
    df: pd.DataFrame,
    prob_column: str,
    target: int,
    candidates: np.ndarray,
    min_rate: float,
    source: str,
) -> float:
    fallback = 0.55 if target == 1 else 0.54
    for threshold in candidates:
        sample = df[df[prob_column] >= threshold]
        if len(sample) < MIN_THRESHOLD_SAMPLES:
            continue
        hit_rate = float((sample["over"] == target).mean())
        if hit_rate >= min_rate:
            side = "over" if target == 1 else "under"
            logger.info(f"Threshold picked to {source} {side}: {threshold}")
            return round(float(threshold), 2)
    return fallback


def fallback_probability(train_df: pd.DataFrame, row: pd.Series) -> float:
    safe_line = max(int(row["line"]), 1)
    highway = str(row["highway"])
    same_highway = train_df[train_df["highway"] == highway].copy()
    same_hour = same_highway[same_highway["hour"] == row["hour"]].copy()

    for sample_base, minimum in (
        (same_hour, GREAT_FALLBACKS_SAMPLES),
        (same_highway, GREAT_FALLBACKS_SAMPLES),
        (same_highway, MIN_FALLBACKS_SAMPLES),
    ):
        for tolerance in TOLERANCES:
            similar = sample_base[
                ((sample_base["line"] - safe_line).abs() / safe_line) <= tolerance
            ]
            if len(similar) >= minimum:
                return float(similar["over"].mean())

    if pd.notna(row.get("highway_over_rate")):
        return float(row["highway_over_rate"])
    if not train_df.empty:
        return float(train_df["over"].mean())
    return 0.5


def blend_with_fallback(model_prob: float, fallback_prob: float, time_in_highway: int) -> float:
    if time_in_highway <= 1:     # Changing pattern to using a bit fallback data if time_in_highway < 5
        return fallback_prob
    if time_in_highway < 3:
        return 0.5 * model_prob + 0.5 * fallback_prob
    if time_in_highway < 4:
        return 0.7 * model_prob + 0.3 * fallback_prob
    if time_in_highway < 5:
        return 0.9 * model_prob + 0.1 * fallback_prob
    return model_prob


def select_thresholds(thresholds: dict[str, Any], highway: str) -> dict[str, Any]:
    return thresholds["per_highway"].get(str(highway), thresholds["global"])


def decide_market(row, prob_over, thresholds):
    highway_thresholds = select_thresholds(thresholds, str(row["highway"]))
    prob_under = 1 - prob_over
    over_th = float(highway_thresholds["over"])
    under_th = float(highway_thresholds["under"])
    if int(row["time_in_highway"]) < 2:
        return "NO BET", None, None
    if float(row["std_line_5"]) > STD_NO_BET_THRESHOLD:
        return "NO BET", None, None
    if prob_over > prob_under:
        if prob_over >= over_th:
            return "BET OVER", "over", over_th
    else:
        if prob_under >= under_th:
            return "BET UNDER", "under", under_th
    return "NO BET", None, None


def backtest_decisions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_prob: np.ndarray,
    thresholds: dict[str, Any],
) -> pd.DataFrame:
    df = test_df.copy()
    df["model_prob_over"] = model_prob
    df["fallback_prob_over"] = [
        fallback_probability(train_df=train_df, row=row)
        for _, row in df.iterrows()
    ]
    df["prob_over"] = [
        blend_with_fallback(
            model_prob=float(row["model_prob_over"]),
            fallback_prob=float(row["fallback_prob_over"]),
            time_in_highway=int(row["time_in_highway"]),
        )
        for _, row in df.iterrows()
    ]
    df["prob_under"] = 1.0 - df["prob_over"]

    decisions = [decide_market(row, float(row["prob_over"]), thresholds) for _, row in df.iterrows()]
    df["decision"] = [decision for decision, _, _ in decisions]
    df["side"] = [side for _, side, _ in decisions]
    df["threshold"] = [threshold for _, _, threshold in decisions]
    df["predicted_over"] = (df["side"] == "over").astype(int)
    df.loc[df["side"].isna(), "predicted_over"] = (
        df.loc[df["side"].isna(), "prob_over"] >= 0.5
    ).astype(int)
    return df


def build_records_live(*, prob_over: float, prob_under: float, threshold: float | None, decision: str):
    if decision == "NO BET" or threshold is None:
        return {
            "prob_over": f"{prob_over:.2f}",
            "prob_under": f"{prob_under:.2f}",
            "decision": decision,
        }

    lean = "over" if prob_over >= prob_under else "under"  # If User want betting yet
    selected_prob = prob_over if lean == "over" else prob_under
    fair_odd = 1 / selected_prob      # Fair odd, how much worth the risk?
    edge_ratio = min(((selected_prob - threshold) / (1 - threshold)), 0.7)
    edge_ratio = float(np.clip(edge_ratio, 0, 0.7))
    appropriate_odd = round(fair_odd * ((1 + GOOD_EDGE) * (1 + edge_ratio)), 2)    # Edge values, how much you're take advantages from your bets?
    strong_odd = round(fair_odd * ((1 + STRONG_EDGE) * (1 + edge_ratio)), 2)
    return {
        "prob_over": f"{prob_over:.2f}",
        "prob_under": f"{prob_under:.2f}",
        "appropriate_odd": f"{appropriate_odd:.2f}",
        "strong_odd": f"{strong_odd:.2f}",
        "lean": lean,
        "decision": decision,
        "threshold": threshold,
    }


def predict(
    engine: Any,
    *,
    id: int,
    opens_at: Any,
    resolved_at: Any,
    highway: str,
    line: int,
    probability: float,
    training: TrainingResult,
) -> dict[str, Any]:
    history_df = pd.read_sql(
        text(
            """
            SELECT id, opens_at, resolved_at, highway, line, over, probability
            FROM api_highways
            WHERE highway = :highway
            ORDER BY id
            """
        ),
        con=engine,
        params={"highway": highway},
        parse_dates=["opens_at", "resolved_at"],
    )
    if history_df.empty:
        raise ValueError("Wasn't possible find any data inside Table...")

    placeholder_over = int(history_df["over"].iloc[-1])
    current_row = pd.DataFrame(
        [
            {
                "id": id,
                "opens_at": pd.to_datetime(opens_at),
                "resolved_at": pd.to_datetime(resolved_at),
                "highway": highway,
                "line": int(line),
                "over": placeholder_over,
                "probability": float(probability),
            }
        ]
    )
    full_df = pd.concat([history_df, current_row], ignore_index=True)
    engineered_features = build_features(full_df)
    current_features = engineered_features[engineered_features["id"] == int(id)]
    if current_features.empty:
        raise ValueError("Unable to build prediction features from the provided history")

    row = current_features.iloc[-1]
    model_prob = float(training.model.predict_proba(row[training.feature_columns].to_frame().T)[0, 1])
    fallback_prob = fallback_probability(train_df=engineered_features[engineered_features["id"] < int(id)], row=row)
    prob_over = blend_with_fallback(
        model_prob=model_prob,
        fallback_prob=fallback_prob,
        time_in_highway=int(row["time_in_highway"]),
    )
    prob_under = 1.0 - prob_over
    decision, side, threshold = decide_market(row, prob_over, training.thresholds)
    record = build_records_live(
        prob_over=prob_over,
        prob_under=prob_under,
        threshold=threshold,
        decision=decision,
    )
    record["side"] = side
    return record


def save_model(training: TrainingResult, path: str | Path = MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(training, file)
    return path


def load_model(path: str | Path = MODEL_PATH) -> TrainingResult:
    with open(path, "rb") as file:
        return pickle.load(file)


def load_db(engine: Any) -> pd.DataFrame:
    df = pd.read_sql("api_highways", con=engine, parse_dates=["resolved_at", "opens_at"])
    # Parse dates ensures that data will be treats like Timestamp
    validate_columns(df)
    return df


def train_from_db(engine: Any) -> TrainingResult:
    df = load_db(engine)
    features = build_features(df)
    return train_model(features)
