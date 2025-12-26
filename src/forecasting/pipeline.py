"""End-to-end forecasting pipeline entrypoint."""
from __future__ import annotations

import argparse
import pathlib

import pandas as pd

from . import data_loader, features
from .modeling import evaluate_model, save_forecast, save_metrics, train_model


DEFAULT_DATA_PATH = pathlib.Path("data/sample_demand.csv")
DEFAULT_TEST_DAYS = 14


def run_pipeline(
    data_path: pathlib.Path,
    artifacts_dir: pathlib.Path,
    test_days: int = DEFAULT_TEST_DAYS,
) -> None:
    df = data_loader.load_timeseries(data_path)
    feature_df = features.build_lagged_features(df)

    # Split after feature generation to ensure test set has the necessary lagged context
    train_df, test_df = data_loader.train_test_split(
        feature_df, test_days=test_days, date_column=data_loader.DEFAULT_DATE_COLUMN
    )

    target_col = data_loader.DEFAULT_TARGET_COLUMN
    model = train_model(train_df, target_column=target_col)
    result = evaluate_model(model, test_df, target_column=target_col)

    metrics_path = artifacts_dir / "metrics.json"
    forecast_path = artifacts_dir / "forecast.csv"

    save_metrics(result.metrics, metrics_path)
    save_forecast(
        dates=test_df[data_loader.DEFAULT_DATE_COLUMN],
        truth=result.truth,
        predictions=result.predictions,
        path=forecast_path,
    )

    print("Metrics saved to", metrics_path)
    print(result.to_json())
    print("Forecast saved to", forecast_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a demand forecast model.")
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the input CSV file containing date and sales columns.",
    )
    parser.add_argument(
        "--artifacts",
        type=pathlib.Path,
        default=pathlib.Path("artifacts"),
        help="Directory where metrics and forecast outputs will be stored.",
    )
    parser.add_argument(
        "--test-days",
        type=int,
        default=DEFAULT_TEST_DAYS,
        help="Number of days to reserve for testing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.data, args.artifacts, test_days=args.test_days)
