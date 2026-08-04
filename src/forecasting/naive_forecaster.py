"""
naive_forecaster.py — The baseline every real model must beat.

WHY THIS EXISTS AS ITS OWN FIRST MODEL: in retail forecasting, "tomorrow
looks like N days ago" is a shockingly strong baseline — strong enough
that plenty of published models fail to beat it. Building and evaluating
this FIRST, before Prophet/LightGBM/TFT, gives every later model an honest
number to clear rather than a vague sense that "lower RMSE is better."

Two variants:
- naive_lag1: yesterday's actual sales.
- naive_seasonal: same weekday last week (lag 7) — usually stronger for
  retail because it respects weekly seasonality that lag1 ignores.
"""

from __future__ import annotations

import polars as pl


def naive_lag1_forecast(
    df: pl.DataFrame,
    target_col: str = "unit_sales",
    group_cols: tuple[str, ...] = ("store_nbr", "item_nbr"),
    date_col: str = "date",
) -> pl.DataFrame:
    """Predict today's sales = yesterday's actual sales."""
    df = df.sort(list(group_cols) + [date_col])
    return df.with_columns(
        pl.col(target_col).shift(1).over(list(group_cols)).alias("naive_lag1_pred")
    )


def naive_seasonal_forecast(
    df: pl.DataFrame,
    target_col: str = "unit_sales",
    group_cols: tuple[str, ...] = ("store_nbr", "item_nbr"),
    date_col: str = "date",
    season_lag: int = 7,
) -> pl.DataFrame:
    """Predict today's sales = sales on the same weekday last week."""
    df = df.sort(list(group_cols) + [date_col])
    return df.with_columns(
        pl.col(target_col).shift(season_lag).over(list(group_cols)).alias("naive_seasonal_pred")
    )
