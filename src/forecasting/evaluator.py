"""
evaluator.py — Forecast evaluation metrics.

WHY THESE METRICS:
- RMSE: standard, penalizes large errors heavily — useful for spotting
  models that get catastrophically wrong on a few series.
- MAE: robust to outliers, easier to interpret in raw units.
- MAPE: percentage-based, business-interpretable, but explodes/undefined
  when actual sales are near zero (common for slow-moving SKUs) — report
  alongside RMSE/MAE, not alone.
- WRMSSE: the M5 competition's own metric. Scales each series' error by
  its own naive-forecast error (so a low-volume SKU being off by 2 units
  isn't judged as harshly as a high-volume SKU being off by 2 units), and
  weights series by importance (e.g. revenue contribution). This is the
  metric that actually matters for a retail forecasting portfolio piece.
- Pinball loss: for probabilistic (quantile) forecasts — rewards a forecast
  for correctly capturing uncertainty, not just the point estimate.

We ALWAYS compute a naive baseline alongside any model and report the
skill score (how much better a model is than naive) — a model that can't
beat "tomorrow will look like today" isn't earning its complexity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Mean Absolute Percentage Error. Rows where |y_true| < epsilon are
    excluded — MAPE is undefined (division by ~0) for near-zero actuals,
    which are common for slow-moving SKUs. Silently including them would
    blow up the metric with meaningless huge percentages.
    """
    mask = np.abs(y_true) >= epsilon
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def wrmsse(
    df: pl.DataFrame,
    actual_col: str,
    pred_col: str,
    naive_pred_col: str,
    weight_col: str,
    group_cols: tuple[str, ...] = ("store_nbr", "item_nbr"),
) -> float:
    """Weighted Root Mean Squared Scaled Error, M5-style.

    For each series: scale its squared errors by the naive forecast's own
    squared error (so an inherently noisy series isn't penalized as
    harshly as an inherently predictable one), then take a weighted
    average across series (weight = e.g. revenue share).
    """
    per_series = (
        df.group_by(list(group_cols))
        .agg(
            ((pl.col(actual_col) - pl.col(pred_col)) ** 2).mean().alias("_mse"),
            ((pl.col(actual_col) - pl.col(naive_pred_col)) ** 2).mean().alias("_naive_mse"),
            pl.col(weight_col).first().alias("_weight"),
        )
        .with_columns(
            (pl.col("_mse") / (pl.col("_naive_mse") + 1e-9)).sqrt().alias("_rmsse")
        )
    )
    total_weight = per_series["_weight"].sum()
    if total_weight == 0:
        return float("nan")
    weighted = (per_series["_rmsse"] * per_series["_weight"]).sum() / total_weight
    return float(weighted)


@dataclass
class EvalReport:
    rmse: float
    mae: float
    mape: float
    n_obs: int

    def summary(self) -> str:
        return (
            f"RMSE: {self.rmse:.3f} units/day | "
            f"MAE: {self.mae:.3f} units/day | "
            f"MAPE: {self.mape:.1%} | "
            f"n={self.n_obs}"
        )


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> EvalReport:
    return EvalReport(
        rmse=rmse(y_true, y_pred),
        mae=mae(y_true, y_pred),
        mape=mape(y_true, y_pred),
        n_obs=len(y_true),
    )
