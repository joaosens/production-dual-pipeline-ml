from __future__ import annotations

import pickle
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from shared.config import SELENIUM_MODEL_PATH
from selenium_pipeline.src.camera_identity import CARAGUATATUBA_HIGHWAY
from selenium_pipeline.src.pipeline.feature_pipeline import (
    MIN_PREDICTION_HISTORY,
    MODEL_FEATURE_COLUMNS,
    REGIME_THRESHOLD,
    build_live_feature_row,
    engineer_feature_frame,
    load_feature_frame_from_db,
)

logger = logging.getLogger(__name__)
sys.modules.setdefault("model_pipeline", sys.modules[__name__])
sys.modules.setdefault("src.model_pipeline", sys.modules[__name__])
sys.modules.setdefault("production_system", sys.modules[__name__])
sys.modules.setdefault("src.production_system", sys.modules[__name__])
sys.modules.setdefault("src.pipeline.model_pipeline", sys.modules[__name__])


class ModelConfig:
    SPLIT_RATIO = 0.7 # Split Train/Test
    MIN_REGIME_SAMPLES = 80 # The minimum required to make predictions possible with this amount of data
    MIN_FALLBACK_SAMPLES = 30 # The minimum required for the break doesn't occurs
    NO_BET_CONTEXT_OBS = 2  # Streak Highway minimum accepted
    STD_THRESHOLD = 10.0 # Threshold to Filter Decision breaks high variance 
    STD_NO_BET_MULTIPLIER = 1.15 # Multiplier to lower restrictive No Bet, increasing volume to bets
    OVER_THRESHOLD_RELAXATION = 0.01 # Multiplier to lower restrictive No Bet, acts on lower threshold to Over
    NORMAL_STD_UNDER_PROBABILITY = 0.56 # Conditional to threshold stays freedom with low variance
    HIGH_STD_UNDER_PROBABILITY = 0.57 # Conditional to threshold stays jail with high variance 
    OVER_CANDIDATES = np.linspace(0.50, 0.60, 11) # Searching the best Global Threshold
    UNDER_CANDIDATES = np.linspace(0.50, 0.60, 11)
    MIN_THRESHOLD_SAMPLES = 8 
    WEIGHT_NEWREGIME = 5  # Influence power of new structure 
    WEIGHT_OLDREGIME = 1
    GOOD_EDGE = 0.05 # Good value to extract of bet
    STRONG_EDGE = 0.08 # Strong value to extract of bet
    MODEL_PATH = SELENIUM_MODEL_PATH
    GBM_PARAMS = {                       # Model Parameters
        "n_estimators": 80,
        "learning_rate": 0.025,
        "max_depth": 2,
        "min_samples_split": 140,
        "min_samples_leaf": 70,
        "subsample": 0.7,
        "random_state": 42,
    }


@dataclass
class VehicleCountPredictor:
    raw_df: pd.DataFrame
    feature_df: pd.DataFrame
    model: Any
    thresholds: dict[str, Any]
    metrics: dict[str, Any]

    def save(self, path: str | Path = ModelConfig.MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file_obj:
            pickle.dump(self, file_obj) # Serialization of model
        return path

    @classmethod
    def load(cls, path: str | Path = ModelConfig.MODEL_PATH) -> "VehicleCountPredictor":
        with Path(path).open("rb") as file_obj:
            return pickle.load(file_obj) # Loading serialized model 

    def predict(
        self,
        db,
        highway: str,
        line: int,
        id_market: int,
    ) -> dict[str, Any]:
        if str(highway).strip().lower() == CARAGUATATUBA_HIGHWAY:           
            raise ValueError(
                "Use the Caraguatatuba highway with KM suffix, for example "
                f"'{CARAGUATATUBA_HIGHWAY}_123.4'."
            )

        history_df = pd.read_sql(
            text(
                """
                SELECT id_market, highway, count, line
                FROM highways
                WHERE highway = :highway
                ORDER BY id_market
                """
            ),
            db,
            params={"highway": highway}, # The argumentation ':highway' used inside text equals highway parameter
        )
        if history_df.empty:
            raise ValueError(f"No rows found in the database for highway '{highway}'")

        recent_counts = history_df["count"].tail(MIN_PREDICTION_HISTORY).astype(int).tolist()
        if not recent_counts:
            raise ValueError(f"Unable to build prediction history for highway '{highway}'")

        current_id = int(id_market) if id_market is not None else int(history_df["id_market"].max())
        regime = int(current_id > REGIME_THRESHOLD)
        model = self.model  
        if model is None:
            raise ValueError("No trained model available for prediction")

        row = build_live_feature_row(
            highway=highway,
            recent_counts=recent_counts,
            line=line,
            id_market=current_id,
            history_length=len(history_df),
        )
        model_prob = float(model.predict_proba(row[MODEL_FEATURE_COLUMNS].to_frame().T)[0, 1]) # Based on features and predicts in binary classification of Over target

        past_df = self.feature_df[self.feature_df["id_market"] < current_id].copy() # Avoid leakage and past is reference to calculates prediction
        if past_df.empty:
            fallback_prob = 0.5
        else:
            regime_df = past_df[past_df["regime"] == regime].copy()
            if regime_df.empty:
                regime_df = past_df
            same_highway = regime_df[regime_df["highway"] == highway].copy()
            safe_line = max(int(line), 1) # Prevents DivisionByZeroError
            fallback_prob = None
            for tolerance in np.arange(0.01, 0.10): # Search past line similar with actual, in 0.01 - 0.10 similarity level compared actual actual
                similar = same_highway[
                    ((same_highway["line"] - safe_line).abs() / safe_line) <= tolerance
                ].copy()
                if len(similar) >= ModelConfig.MIN_FALLBACK_SAMPLES:
                    fallback_prob = float(similar["over"].mean())
                    break
            if fallback_prob is None and len(same_highway) >= ModelConfig.MIN_FALLBACK_SAMPLES:
                fallback_prob = float(same_highway["over"].mean())
            if fallback_prob is None:
                similar_global = regime_df[
                    ((regime_df["line"] - safe_line).abs() / safe_line) <= 0.10
                ].copy()
                if len(similar_global) >= ModelConfig.MIN_FALLBACK_SAMPLES:
                    fallback_prob = float(similar_global["over"].mean())
            if fallback_prob is None:
                fallback_prob = float(regime_df["over"].mean())

        if int(row["time_in_highway"]) <= 1:         # Mixing streak past highways together Fallback if necessary
            prob_over = fallback_prob
        elif int(row["time_in_highway"]) < 3:       
            prob_over = 0.5 * model_prob + 0.5 * fallback_prob
        elif int(row["time_in_highway"]) < 4:
            prob_over = 0.7 * model_prob + 0.3 * fallback_prob
        elif int(row["time_in_highway"]) < 5: 
            prob_over = 0.9 * model_prob + 0.1 * fallback_prob
        else:
            prob_over = model_prob

        prob_over = float(np.clip(prob_over, 1e-6, 1 - 1e-6))   # Establishing an accepted minimum and maximum in probability
        prob_under = 1.0 - prob_over
        lean = "over" if prob_over >= prob_under else "under"  # If User want betting yet  

        threshold_bundle = self.thresholds.get(
            highway,
            self.thresholds.get("global", {"over": 0.55, "under": 0.54, "source": "global"}),
        )      # Based on highway, if case hasn't catch highway, and case hasn't as well catch global, case hasn't get default value
        over_threshold = max(float(threshold_bundle["over"]), 0.50)
        under_threshold = (
            ModelConfig.HIGH_STD_UNDER_PROBABILITY
            if float(row["std3"]) > ModelConfig.STD_THRESHOLD
            else max(float(threshold_bundle["under"]), ModelConfig.NORMAL_STD_UNDER_PROBABILITY)
        )  

        if int(row["time_in_highway"]) < ModelConfig.NO_BET_CONTEXT_OBS:       # Filter Decision occurs about these conditions, if agree/disagree
            decision, side = "NO BET", None
        elif float(row["std3"]) > ModelConfig.STD_THRESHOLD * ModelConfig.STD_NO_BET_MULTIPLIER:
            decision, side = "NO BET", None
        elif prob_over >= over_threshold:
            decision, side = "BET OVER", "over"
        elif prob_under >= under_threshold:
            decision, side = "BET UNDER", "under"
        else:
            decision, side = "NO BET", None

        selected_prob = prob_over if lean == "over" else prob_under
        selected_threshold = over_threshold if lean == "over" else under_threshold
        fair_odd = 1 / selected_prob      # Fair odd, how much worth the risk?
        edge_ratio = min(((selected_prob - selected_threshold) / (1 - selected_threshold)), 0.7)
        edge_ratio = float(np.clip(edge_ratio, 0, 0.7))
        if selected_prob <= selected_threshold:
            appropriate_odd = None
            strong_odd = None
            threshold_key = f"{threshold_bundle.get('source', 'global')}_{lean}"
        else:
            appropriate_odd = round(fair_odd * ((1 + ModelConfig.GOOD_EDGE) * (1 + edge_ratio)), 2)    # Edge values, how much you're take advantages from your bets?
            strong_odd = round(fair_odd * ((1 + ModelConfig.STRONG_EDGE) * (1 + edge_ratio)), 2)
            threshold_key = f"{threshold_bundle.get('source', 'global')}_{lean}"

        return {
            "prob_over": f"{prob_over:.2f}",
            "prob_under": f"{prob_under:.2f}",
            "appropriate_odd": f"{appropriate_odd:.2f}" if isinstance(appropriate_odd, float) else None,
            "strong_odd": f"{strong_odd:.2f}" if isinstance(strong_odd, float) else None,
            "lean": lean,
            "decision": decision,
            "side": side,
            threshold_key: round(selected_threshold, 2),
        }

def _load_frames(
    db=None,
    raw_df: pd.DataFrame | None = None,
    emit_diagnostics: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    provided = [db is not None, raw_df is not None]
    if sum(provided) != 1:
        raise ValueError("Provide exactly one data source: db, or raw_df")

    if db is not None:
        raw_history = pd.read_sql("highways", db)
        feature_df = load_feature_frame_from_db(db, emit_diagnostics=emit_diagnostics)
    else:
        raw_history = raw_df.copy()
        feature_df = engineer_feature_frame(raw_history, emit_diagnostics=emit_diagnostics)

    raw_history = raw_history.drop_duplicates(subset="id_market", keep="last").reset_index(drop=True)
    feature_df = feature_df.sort_values("id_market").dropna(
        subset=["over", "regime", *MODEL_FEATURE_COLUMNS]
    ).reset_index(drop=True)
    return raw_history, feature_df


def _fit_model(train_df: pd.DataFrame, sample_weight: np.ndarray | None = None):
    y_train = train_df["over"]
    if y_train.nunique() < 2:
        raise ValueError("Training data must contain both classes")

    cv = min(5, int(y_train.value_counts().min()))
    if cv < 2:
        raise ValueError("Training data must contain at least two samples per class")

    base_model = GradientBoostingClassifier(**ModelConfig.GBM_PARAMS)
    model = CalibratedClassifierCV(base_model, method="sigmoid", cv=cv)
    model.fit(train_df[MODEL_FEATURE_COLUMNS], y_train, sample_weight=sample_weight)
    return model


def _train_regime(feature_df: pd.DataFrame) -> tuple[Any | None, dict[str, Any], dict[str, Any]]:
    feature_df = feature_df.sort_values("id_market").reset_index(drop=True)
    df_old = feature_df[feature_df["regime"] == 0].sort_values("id_market").reset_index(drop=True)
    df_new = feature_df[feature_df["regime"] == 1].sort_values("id_market").reset_index(drop=True)
    split_old = int(len(df_old) * ModelConfig.SPLIT_RATIO)   # Split Train/Test
    split_new = int(len(df_new) * ModelConfig.SPLIT_RATIO)
    train_df = pd.concat([df_old.iloc[:split_old], df_new.iloc[:split_new]], ignore_index=True).copy()
    test_df = pd.concat([df_old.iloc[split_old:], df_new.iloc[split_new:]], ignore_index=True).copy()
    sample_weight = np.where(
        train_df["regime"] == 1,
        ModelConfig.WEIGHT_NEWREGIME,
        ModelConfig.WEIGHT_OLDREGIME,
    )
    model = _fit_model(train_df, sample_weight=sample_weight)

    train_prob = model.predict_proba(train_df[MODEL_FEATURE_COLUMNS])[:, 1]
    test_prob = model.predict_proba(test_df[MODEL_FEATURE_COLUMNS])[:, 1]
    train_threshold = float(np.percentile(train_prob, 100 * (1 - float(train_df["over"].mean()))))   # Detects probabilitys above thresholds by 'Over' mean
    train_pred = (train_prob > train_threshold).astype(int)
    test_pred = (test_prob > train_threshold).astype(int)

    print(f"TRAIN Mean prob: {float(train_prob.mean()):.2f}")
    print(f"TRAIN Pred OVER rate: {float((train_pred == 1).mean()):.2f}")
    print(f"TRAIN True OVER rate: {float(train_df['over'].mean()):.2f}")
    print(f"TEST Mean prob: {float(test_prob.mean()):.2f}")
    print(f"TEST Pred OVER rate: {float((test_pred == 1).mean()):.2f}")
    print(f"TEST True OVER rate: {float(test_df['over'].mean()):.2f}")

    thresholds_df = train_df[["highway", "over"]].copy()
    thresholds_df["prob_over"] = train_prob
    thresholds_df["prob_under"] = 1.0 - train_prob

    global_over = 0.55
    global_under = 0.54
    for threshold in ModelConfig.OVER_CANDIDATES:            # Picking the best threshold of Global Over 
        sample = thresholds_df[thresholds_df["prob_over"] >= threshold]
        if len(sample) >= ModelConfig.MIN_THRESHOLD_SAMPLES:
            over_rate = round(float((sample["over"] == 1).mean()), 2)     
            if over_rate > 0.65:
                global_over = round(float(threshold), 2) 
                break
    for threshold in ModelConfig.UNDER_CANDIDATES:
        sample = thresholds_df[thresholds_df["prob_under"] >= threshold]        # Picking the best threshold of Global Under
        if len(sample) >= ModelConfig.MIN_THRESHOLD_SAMPLES:
            under_rate = round(float((sample["over"] == 0).mean()), 2)     
            if under_rate > 0.65:
                global_under = round(float(threshold), 2)
                break
    thresholds: dict[str, Any] = {
        "global": {"over": float(global_over), "under": float(global_under), "source": "global"}
    }
    logger.info(f"Approved global over thresholds: {global_over}")
    logger.info(f"Approved global under thresholds: {global_under}")
    for highway, highway_df in thresholds_df.groupby("highway"): 
        over_threshold = global_over
        under_threshold = global_under
        for threshold in ModelConfig.OVER_CANDIDATES:        # Picking the best threshold of Highway Over
            sample = highway_df[highway_df["prob_over"] >= threshold]
            if len(sample) >= ModelConfig.MIN_THRESHOLD_SAMPLES:
                over_rate = round(float((sample["over"] == 1).mean()), 2)     
                if over_rate > 0.70:
                    over_threshold = round(float(threshold), 2)
                    break
        for threshold in ModelConfig.UNDER_CANDIDATES:       # Picking the best threshold of Highway Under  
            sample = highway_df[highway_df["prob_under"] >= threshold]
            if len(sample) >= ModelConfig.MIN_THRESHOLD_SAMPLES:
                under_rate = round(float((sample["over"] == 0).mean()), 2)     
                if under_rate > 0.70:
                    under_threshold = round(float(threshold), 2)
                    break
        thresholds[str(highway)] = {
            "over": float(over_threshold),
            "under": float(under_threshold),
            "source": "highway",
        }
        logger.info(f"Approved highway over thresholds for {highway}: {over_threshold}")
        logger.info(f"Approved highway under thresholds for {highway}: {under_threshold}")

    metrics = {
        "available": True,
        "reason": None,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "train_accuracy": float(accuracy_score(train_df["over"], train_pred)),     # Compare y_true vs y_pred (Measure if model correctly predicted the value)
        "test_accuracy": float(accuracy_score(test_df["over"], test_pred)),  
        "train_log_loss": float(log_loss(train_df["over"], train_prob)),           # Compare y_true vs y_prob (Measure if model hit with confidence)
        "test_log_loss": float(log_loss(test_df["over"], test_prob)),
        "train_auc": float(roc_auc_score(train_df["over"], train_prob)) if train_df["over"].nunique() == 2 else None, # Available if model separates the classes well 
        "test_auc": float(roc_auc_score(test_df["over"], test_prob)) if test_df["over"].nunique() == 2 else None,
    }
    return model, metrics, thresholds


def train_predictor(         # Train model within two classes of regime 
    *,
    db=None,
    raw_df: pd.DataFrame | None = None,
    emit_diagnostics: bool = False,
) -> tuple[VehicleCountPredictor, dict[str, Any]]:
    raw_history, feature_df = _load_frames(
        db=db,
        raw_df=raw_df,
        emit_diagnostics=emit_diagnostics,
    )


    model, metrics, thresholds = _train_regime(feature_df)

    metrics = {
        **metrics,
        "feature_rows": len(feature_df),
        "feature_columns": list(MODEL_FEATURE_COLUMNS),
    }
    predictor = VehicleCountPredictor(
        raw_df=raw_history.sort_values("id_market").reset_index(drop=True),
        feature_df=feature_df.sort_values("id_market").reset_index(drop=True),
        model=model,
        thresholds=thresholds,
        metrics=metrics,
    )
    return predictor, metrics


def train_and_save_predictor(
    *,
    db=None,
    raw_df: pd.DataFrame | None = None,
    model_path: str | Path = ModelConfig.MODEL_PATH,
    emit_diagnostics: bool = False,
) -> tuple[VehicleCountPredictor, Path, dict[str, Any]]:
    predictor, metrics = train_predictor(
        db=db,
        raw_df=raw_df,
        emit_diagnostics=emit_diagnostics,
    )
    return predictor, predictor.save(model_path), metrics


def load_saved_predictor(
    model_path: str | Path = ModelConfig.MODEL_PATH,
) -> VehicleCountPredictor:
    return VehicleCountPredictor.load(model_path)


def predict_from_database(
    db,
    highway: str,
    line: int,
    id_market: int | None = None,
    model_path: str | Path = ModelConfig.MODEL_PATH,
) -> dict[str, Any]:
    return load_saved_predictor(model_path).predict(
        db=db,
        highway=highway,
        line=line,
        id_market=id_market,
    )


def predict(
    db,
    highway: str,
    line: int,
    id_market: int | None = None,
    model_path: str | Path = ModelConfig.MODEL_PATH,
) -> dict[str, Any]:
    return predict_from_database(
        db=db,
        highway=highway,
        line=line,
        id_market=id_market,
        model_path=model_path,
    )


def build_production_system(
    *,
    db=None,
    raw_df: pd.DataFrame | None = None,
    emit_diagnostics: bool = False,
) -> tuple[VehicleCountPredictor, Any, pd.DataFrame, dict[str, Any]]:
    predictor, metrics = train_predictor(
        db=db,
        raw_df=raw_df,
        emit_diagnostics=emit_diagnostics,
    )
    return predictor, predictor.model, predictor.feature_df, metrics
