"""
lgbm_forecaster.py — Global LightGBM demand forecaster.

WHY ONE GLOBAL MODEL, NOT ONE PER SERIES:
A single LightGBM model trained across every (store, item) series shares
information: patterns learned from a well-stocked, well-observed series
(e.g. what a promotion does to sales) transfer to sparse or newer series
that don't have enough history on their own to learn that relationship
independently. This is standard practice in modern large-scale retail
forecasting (every M5 competition winner used a global-model approach)
and is why LightGBM, not "Prophet per SKU", is the model we scale to the
full item catalog with.

WHY onpromotion (TODAY's value, not just the lag) IS a legitimate feature:
unlike the sales lags, onpromotion for the forecast date is decided by the
retailer in advance — it's known at forecast time, not leaked from the
future. Favorita's own test set includes onpromotion for the dates being
forecast, for exactly this reason.

CATEGORICAL FEATURES: family/city/state/store type/cluster/class/store_nbr/
item_nbr are cast to pandas 'category' dtype and passed to LightGBM as
native categoricals, which lets it split on them directly rather than
needing one-hot columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

FEATURE_COLS = [
    "unit_sales_lag_1", "unit_sales_lag_7", "unit_sales_lag_14", "unit_sales_lag_28",
    "unit_sales_roll_mean_7", "unit_sales_roll_std_7",
    "unit_sales_roll_mean_28", "unit_sales_roll_std_28",
    "onpromotion", "onpromotion_lag_1", "onpromotion_roll_count_7",
    "oil_price", "oil_price_lag_1", "oil_price_roll_mean_7",
    "day_of_week", "is_weekend", "month", "day_of_month", "week_of_year",
    "days_to_payday", "is_holiday", "is_earthquake_period",
    "perishable", "store_nbr", "item_nbr", "family", "city", "state", "type", "cluster", "class",
]

CATEGORICAL_COLS = ["store_nbr", "item_nbr", "family", "city", "state", "type", "cluster", "class"]

TARGET_COL = "unit_sales"


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """log1p that also handles negative values (returns), via sign * log1p(|x|).

    WHY NEEDED: unit_sales is heavily right-skewed (EDA: mean 8.2, std 31.6),
    and training a plain squared-error model on the raw scale lets a handful
    of high-volume items dominate the loss — this is why nearly every serious
    solution to this exact dataset trains on a log-transformed target instead.
    Plain log1p breaks on the negative values we have (returns), so we use
    the signed variant: it compresses the scale the same way for positive
    sales while still handling negative ones without dropping that signal.
    """
    return np.sign(x) * np.log1p(np.abs(x))


def signed_expm1(x: np.ndarray) -> np.ndarray:
    """Inverse of signed_log1p — back to raw unit_sales scale."""
    return np.sign(x) * np.expm1(np.abs(x))


def to_lgbm_frame(df: pl.DataFrame) -> pd.DataFrame:
    """Convert the Phase 1 feature table to a pandas frame ready for LightGBM,
    with categorical columns properly typed."""
    pdf = df.select(["date", TARGET_COL] + FEATURE_COLS).to_pandas()
    for col in CATEGORICAL_COLS:
        pdf[col] = pdf[col].astype("category")
    return pdf


def time_based_split(pdf: pd.DataFrame, horizon_days: int = 28) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date, not randomly — the last `horizon_days` calendar days
    (across ALL series) become the test set. A random row split would leak
    future information into training via same-series-different-day rows.
    """
    cutoff = pdf["date"].max() - pd.Timedelta(days=horizon_days)
    train = pdf[pdf["date"] <= cutoff]
    test = pdf[pdf["date"] > cutoff]
    return train, test


@dataclass
class LGBMResult:
    model: lgb.Booster
    test_pred: np.ndarray
    test_true: np.ndarray
    test_df: pd.DataFrame


def fit_and_forecast(
    pdf: pd.DataFrame,
    horizon_days: int = 28,
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    num_leaves: int = 63,
    objective: str = "regression",
    tweedie_variance_power: float = 1.1,
) -> LGBMResult:
    """
    objective: "regression" (plain L2 on raw units), "regression_log" (train
    on signed_log1p, evaluate back on raw units — tends to help MAPE but can
    hurt RMSE via back-transform amplification of errors), or "tweedie" (a
    loss function built for right-skewed, zero-inflated non-negative data —
    the standard choice for this exact kind of retail sales forecasting,
    used directly on the raw scale with no back-transform step at all).

    NOTE: Tweedie requires a non-negative target. When objective="tweedie",
    the (already-clipped, still occasionally negative due to returns) target
    is floored at 0 for TRAINING purposes only — evaluation still compares
    against the true raw values (including any negative ones), so we're
    honest about how well the non-negative-only model does against reality.
    """
    train, test = time_based_split(pdf, horizon_days=horizon_days)

    X_train, y_train_raw = train[FEATURE_COLS], train[TARGET_COL]
    X_test, y_test_raw = test[FEATURE_COLS], test[TARGET_COL]

    params = {
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "verbosity": -1,
    }

    if objective == "regression_log":
        y_train = signed_log1p(y_train_raw.to_numpy())
        params.update({"objective": "regression", "metric": "rmse"})
    elif objective == "tweedie":
        y_train = y_train_raw.clip(lower=0)
        params.update({
            "objective": "tweedie",
            "tweedie_variance_power": tweedie_variance_power,
            "metric": "rmse",
        })
    else:
        y_train = y_train_raw
        params.update({"objective": "regression", "metric": "rmse"})

    train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL_COLS)
    # valid_sets=[train_set] + log_evaluation gives periodic RMSE printouts
    # during training (LightGBM is otherwise completely silent) — this is
    # training-set RMSE for visibility only, NOT the held-out test score;
    # the real evaluation still happens via evaluator.py on X_test below.
    model = lgb.train(
        params, train_set, num_boost_round=n_estimators,
        valid_sets=[train_set], valid_names=["train"],
        callbacks=[lgb.log_evaluation(period=50)],
    )

    raw_pred = model.predict(X_test)
    test_pred = signed_expm1(raw_pred) if objective == "regression_log" else raw_pred

    return LGBMResult(model=model, test_pred=test_pred, test_true=y_test_raw.to_numpy(), test_df=test)
