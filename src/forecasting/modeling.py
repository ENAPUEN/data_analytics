"""Model training and evaluation helpers."""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class ForecastResult:
    predictions: pd.Series
    truth: pd.Series
    metrics: dict[str, float]

    def to_json(self) -> str:
        return json.dumps(self.metrics, indent=2)


@dataclass
class ForecastModel:
    model: RandomForestRegressor
    feature_columns: list[str]

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict(features[self.feature_columns])



def train_model(
    feature_df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str] | None = None,
    random_state: int = 42,
) -> ForecastModel:
    """Train a random forest regressor using the provided features."""

    if feature_columns is None:
        feature_columns = [col for col in feature_df.columns if col != target_column]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(feature_df[feature_columns], feature_df[target_column])
    return ForecastModel(model=model, feature_columns=feature_columns)


def evaluate_model(
    model: ForecastModel,
    features: pd.DataFrame,
    target_column: str,
) -> ForecastResult:
    """Generate predictions and compute error metrics."""

    preds = model.predict(features)
    truth = features[target_column]
    rmse = float(np.sqrt(mean_squared_error(truth, preds)))
    mae = float(mean_absolute_error(truth, preds))
    mape = float(np.mean(np.abs((truth - preds) / truth)) * 100)
    metrics = {"rmse": rmse, "mae": mae, "mape": mape}
    return ForecastResult(predictions=pd.Series(preds), truth=truth.reset_index(drop=True), metrics=metrics)


def save_metrics(metrics: dict[str, Any], path: pathlib.Path | str) -> None:
    """Save metrics to a JSON file."""

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(metrics, f, indent=2)


def save_forecast(
    dates: pd.Series,
    truth: pd.Series,
    predictions: pd.Series,
    path: pathlib.Path | str,
) -> None:
    """Persist forecast outputs for inspection."""

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(dates).dt.date,
            "actual": truth,
            "predicted": predictions,
        }
    )
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
