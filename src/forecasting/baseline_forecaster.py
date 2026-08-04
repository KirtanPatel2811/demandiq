"""
baseline_forecaster.py — Prophet forecasting per (store, family) series.

WHY PROPHET FIRST, BEFORE LIGHTGBM/TFT:
Prophet is an interpretable, univariate-per-series model that's fast to
fit and gives us calendar-effect decomposition (trend/weekly/yearly) for
free — useful both as a second baseline (after naive) and as a sanity
check for later, more opaque models (if LightGBM's forecast disagrees
wildly with Prophet's decomposition, that's worth investigating before
trusting LightGBM).

WHY PER (STORE, FAMILY), NOT PER ITEM:
Fitting one Prophet model per individual SKU (4,100+ items x 54 stores)
would mean tens of thousands of models — impractical for a portfolio
project and mostly redundant, since items within the same family at the
same store tend to share seasonality/trend shape. We aggregate to
(store, family) daily totals for Prophet, and let LightGBM (next) handle
item-level granularity as a single global model instead.

REGRESSORS: rather than using Prophet's built-in generic country-holiday
calendar, we reuse the is_holiday / is_earthquake_period / onpromotion /
oil_price columns already built and validated in Phase 1 — they already
correctly handle Favorita's transferred-holiday logic, which a generic
holiday calendar would not.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import polars as pl
from prophet import Prophet

REGRESSOR_COLS = ["onpromotion_rate", "oil_price", "is_holiday", "is_earthquake_period"]


def prepare_series(df: pl.DataFrame, store_nbr: int, family: str) -> pd.DataFrame:
    """Aggregate a (store, family) slice to one row per day, in Prophet's
    required ds/y format, with regressor columns attached.

    onpromotion is averaged (not summed) across items in the family/day,
    giving a 0-1 "share of items on promotion that day" regressor —
    summing would conflate "more items in the family" with "more promo
    activity", since family size varies.
    """
    series = (
        df.filter((pl.col("store_nbr") == store_nbr) & (pl.col("family") == family))
        .group_by("date")
        .agg(
            pl.col("unit_sales").sum().alias("y"),
            pl.col("onpromotion").cast(pl.Float64).mean().alias("onpromotion_rate"),
            pl.col("oil_price").first().alias("oil_price"),
            pl.col("is_holiday").first().alias("is_holiday"),
            pl.col("is_earthquake_period").first().alias("is_earthquake_period"),
        )
        .sort("date")
        .rename({"date": "ds"})
    )
    pdf = series.to_pandas()
    pdf["is_holiday"] = pdf["is_holiday"].astype(float)
    pdf["is_earthquake_period"] = pdf["is_earthquake_period"].astype(float)
    pdf["oil_price"] = pdf["oil_price"].ffill().bfill()  # Prophet regressors can't have NaNs
    return pdf


@dataclass
class ProphetResult:
    forecast: pd.DataFrame
    model: Prophet
    train: pd.DataFrame
    test: pd.DataFrame


def fit_and_forecast(pdf: pd.DataFrame, horizon_days: int = 28) -> ProphetResult:
    """Fit Prophet on all but the last `horizon_days`, forecast that holdout."""
    train = pdf.iloc[:-horizon_days].copy()
    test = pdf.iloc[-horizon_days:].copy()

    model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    for col in REGRESSOR_COLS:
        model.add_regressor(col)
    model.fit(train)

    future = pdf[["ds"] + REGRESSOR_COLS].copy()
    forecast = model.predict(future)

    return ProphetResult(forecast=forecast, model=model, train=train, test=test)
