"""Data loading utilities for the forecasting pipeline."""
from __future__ import annotations

import datetime as dt
import pathlib
from typing import Iterable

import pandas as pd

DEFAULT_DATE_COLUMN = "date"
DEFAULT_TARGET_COLUMN = "sales"


def parse_date(value: str) -> dt.date:
    """Parse a date string in ISO format.

    Args:
        value: Date string.

    Returns:
        Parsed :class:`datetime.date`.
    """

    return dt.date.fromisoformat(value)


def load_timeseries(
    path: pathlib.Path | str,
    date_column: str = DEFAULT_DATE_COLUMN,
    target_column: str = DEFAULT_TARGET_COLUMN,
    dropna: bool = True,
) -> pd.DataFrame:
    """Load a time series CSV file.

    Args:
        path: CSV location.
        date_column: Column containing the date information.
        target_column: Name of the target column.
        dropna: Whether to drop rows containing nulls in date or target columns.

    Returns:
        DataFrame sorted by date with parsed ``datetime`` column.
    """

    path = pathlib.Path(path)
    df = pd.read_csv(path)

    if date_column not in df.columns:
        raise ValueError(f"Missing required date column '{date_column}'")
    if target_column not in df.columns:
        raise ValueError(f"Missing required target column '{target_column}'")

    df[date_column] = pd.to_datetime(df[date_column], format="%Y-%m-%d")
    if dropna:
        df = df.dropna(subset=[date_column, target_column])

    df = df.sort_values(date_column).reset_index(drop=True)
    return df[[date_column, target_column]]


def train_test_split(
    df: pd.DataFrame,
    test_days: int,
    date_column: str = DEFAULT_DATE_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a dataframe into train and test sets based on chronology.

    Args:
        df: Full time series dataframe.
        test_days: Number of final days to reserve for testing.
        date_column: Name of the date column.

    Returns:
        Tuple of (train_df, test_df).
    """

    if test_days <= 0:
        raise ValueError("test_days must be positive")

    df = df.sort_values(date_column)
    split_index = len(df) - test_days
    if split_index <= 0:
        raise ValueError("Not enough rows for the requested test size")

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def add_calendar_features(dates: Iterable[pd.Timestamp]) -> pd.DataFrame:
    """Generate calendar-based features for a sequence of timestamps."""

    series = pd.Series(pd.to_datetime(list(dates)))
    return pd.DataFrame(
        {
            "month": series.dt.month,
            "dayofweek": series.dt.dayofweek,
            "weekofyear": series.dt.isocalendar().week.astype(int),
        }
    )
