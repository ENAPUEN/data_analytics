"""Feature engineering utilities for time series."""
from __future__ import annotations

import pandas as pd

from .data_loader import DEFAULT_DATE_COLUMN, DEFAULT_TARGET_COLUMN


def build_lagged_features(
    df: pd.DataFrame,
    lags: list[int] | tuple[int, ...] = (1, 7, 14),
    rolling_window: int = 7,
    date_column: str = DEFAULT_DATE_COLUMN,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> pd.DataFrame:
    """Create supervised-learning features from a univariate time series.

    Args:
        df: Input dataframe with date and target columns.
        lags: Lag offsets (in days) to include.
        rolling_window: Rolling window (in days) used for mean and std features.
        date_column: Name of the date column.
        target_column: Target column name.

    Returns:
        Dataframe containing ``date``, engineered features, and the target.
    """

    df_sorted = df.sort_values(date_column).reset_index(drop=True)
    feature_df = df_sorted[[date_column, target_column]].copy()

    for lag in lags:
        feature_df[f"lag_{lag}"] = feature_df[target_column].shift(lag)

    rolling = feature_df[target_column].rolling(window=rolling_window)
    feature_df["rolling_mean"] = rolling.mean()
    feature_df["rolling_std"] = rolling.std()

    feature_df = feature_df.dropna().reset_index(drop=True)
    return feature_df
