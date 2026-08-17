"""
uplift_model.py — Meta-learners for heterogeneous promotion treatment
effects (CATE — Conditional Average Treatment Effect).

WHY META-LEARNERS, AFTER DiD AND SCM:
DiD and SCM answer "did THIS SPECIFIC promotion event work" for one item
at a time — useful for auditing individual campaigns, but slow to scale
across a whole catalog. Meta-learners flip the question: using ALL
promotion/non-promotion observations across every item and store at once,
learn how the promotion effect varies by item/store characteristics.
Output: a predicted lift for EVERY item, not just the ones hand-picked
for DiD/SCM — this is the foundation Phase 5's promotion recommender
will build on.

HONEST CAVEAT — THIS IS OBSERVATIONAL, NOT RANDOMIZED:
Real promotion assignment isn't random (Phase 1 EDA found perishables and
higher-volume items get promoted far more often) — so meta-learner CATE
estimates are only as trustworthy as the confounders included as
features. We include recent-sales-LAG/rolling features specifically to
control for the main known confounder (bigger sellers get promoted more).
This is the standard caveat for any meta-learner on observational data:
it estimates the effect adjusted for OBSERVED confounders, not a
randomized-experiment-grade causal effect. DiD/SCM on individual events
remain the gold-standard spot-check; meta-learners trade some of that
rigor for the ability to score the entire catalog at once.

S-LEARNER: one model, treatment flag as a feature.
    CATE(x) = model.predict(x, T=1) − model.predict(x, T=0)
Simple, but a regularized model can end up "ignoring" the treatment
feature if it's just one of many — understating real heterogeneity.

T-LEARNER: two SEPARATE models, one trained only on treated rows, one
only on control rows.
    CATE(x) = model_treated.predict(x) − model_control.predict(x)
Avoids the S-learner's risk, but can be noisier when the treated sample
is much smaller than control (promotions are ~9% of rows here).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

FEATURE_COLS = [
    "unit_sales_lag_7", "unit_sales_roll_mean_7", "unit_sales_roll_mean_28",
    "day_of_week", "is_weekend", "month", "is_holiday", "is_earthquake_period",
    "perishable", "family", "city", "state", "type", "cluster", "class",
]
CATEGORICAL_COLS = ["day_of_week", "month", "family", "city", "state", "type", "cluster", "class"]
TREATMENT_COL = "onpromotion"
TARGET_COL = "unit_sales"

LGB_PARAMS = {"objective": "regression", "metric": "rmse", "learning_rate": 0.05,
              "num_leaves": 31, "verbosity": -1,
              # WHY THESE THREE: the 'class' feature is a fine-grained item
              # sub-category with hundreds of distinct values. Combined with
              # sparse per-item treated/control counts (~9.2% promoted
              # overall, less for many individual items), an unregularized
              # tree can carve out a leaf for essentially one item's noisy
              # handful of observations and call that "the treatment
              # effect" — this is what produced the ±200 unit/day estimates
              # before this fix. min_child_samples forces each leaf to
              # aggregate enough real observations before committing to a
              # value; the L2 term shrinks extreme leaf estimates toward
              # zero rather than letting a lucky/unlucky small sample stand.
              "min_child_samples": 200, "lambda_l2": 5.0}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """log1p that also handles negative values (returns), via sign * log1p(|x|).

    WHY NEEDED HERE: unit_sales is heavily right-skewed (Phase 1 EDA: mean
    8.2, std 31.6). Training S/T-learner base models directly on the raw
    scale lets a handful of high-volume item/category combinations —
    especially ones with FEW observations in the smaller treated group
    (~9.2% of rows) — dominate the loss and produce wildly overfit,
    implausible CATE estimates (we saw values up to ±200+ units/day before
    this fix, against a real range of roughly 0.6-5.4 units/day from the
    careful single-item DiD/SCM analysis). This is the identical fix
    already validated for LightGBM forecasting in Phase 2.
    """
    return np.sign(x) * np.log1p(np.abs(x))


def signed_expm1(x: np.ndarray) -> np.ndarray:
    """Inverse of signed_log1p — back to raw unit_sales scale."""
    return np.sign(x) * np.expm1(np.abs(x))


def prepare_uplift_frame(df: pl.DataFrame) -> pd.DataFrame:
    """Select and type the columns needed for uplift modeling.

    NOTE: unit_sales_lag_7 / roll_mean_7 / roll_mean_28 are Phase 1
    shift-then-roll features, so they reflect history strictly BEFORE the
    current day — safe to use as pre-treatment confounder controls (they
    don't leak same-day promotion or sales info). Rows without full lag
    history (first 28 days of each series) are dropped since S/T-learners
    need complete feature rows, unlike LightGBM's forecasting use which
    tolerates NaN.
    """
    pdf = df.select([TARGET_COL, TREATMENT_COL] + FEATURE_COLS).to_pandas()
    pdf = pdf.dropna(subset=FEATURE_COLS)
    for col in CATEGORICAL_COLS:
        pdf[col] = pdf[col].astype("category")
    pdf[TREATMENT_COL] = pdf[TREATMENT_COL].astype(bool)
    return pdf


def _train_lgb(X: pd.DataFrame, y: pd.Series, n_estimators: int = 300) -> lgb.Booster:
    train_set = lgb.Dataset(X, label=y, categorical_feature=CATEGORICAL_COLS)
    return lgb.train(LGB_PARAMS, train_set, num_boost_round=n_estimators)


@dataclass
class UpliftResult:
    cate: np.ndarray          # predicted individual treatment effect, one per row
    ate: float                # average treatment effect across all rows
    method: str

    def summary(self) -> str:
        return (
            f"{self.method} — Average Treatment Effect (ATE): {self.ate:+.3f} units/day\n"
            f"CATE distribution: min={self.cate.min():.2f}, "
            f"25%={np.percentile(self.cate, 25):.2f}, "
            f"median={np.median(self.cate):.2f}, "
            f"75%={np.percentile(self.cate, 75):.2f}, "
            f"max={self.cate.max():.2f}\n"
            f"Share of rows with predicted POSITIVE effect: {(self.cate > 0).mean():.1%}"
        )


def fit_s_learner(pdf: pd.DataFrame, n_estimators: int = 300, log_transform: bool = True) -> UpliftResult:
    X = pdf[FEATURE_COLS + [TREATMENT_COL]].copy()
    y_raw = pdf[TARGET_COL]
    y = pd.Series(signed_log1p(y_raw.to_numpy()), index=y_raw.index) if log_transform else y_raw
    model = _train_lgb(X, y, n_estimators)

    X1 = X.copy(); X1[TREATMENT_COL] = True
    X0 = X.copy(); X0[TREATMENT_COL] = False
    pred1, pred0 = model.predict(X1), model.predict(X0)
    if log_transform:
        pred1, pred0 = signed_expm1(pred1), signed_expm1(pred0)
    cate = pred1 - pred0
    return UpliftResult(cate=cate, ate=float(cate.mean()), method="S-Learner")


def fit_t_learner(pdf: pd.DataFrame, n_estimators: int = 300, log_transform: bool = True) -> UpliftResult:
    treated = pdf[pdf[TREATMENT_COL]]
    control = pdf[~pdf[TREATMENT_COL]]

    y_treated = pd.Series(signed_log1p(treated[TARGET_COL].to_numpy()), index=treated.index) if log_transform else treated[TARGET_COL]
    y_control = pd.Series(signed_log1p(control[TARGET_COL].to_numpy()), index=control.index) if log_transform else control[TARGET_COL]

    model_treated = _train_lgb(treated[FEATURE_COLS], y_treated, n_estimators)
    model_control = _train_lgb(control[FEATURE_COLS], y_control, n_estimators)

    X_all = pdf[FEATURE_COLS]
    pred_treated, pred_control = model_treated.predict(X_all), model_control.predict(X_all)
    if log_transform:
        pred_treated, pred_control = signed_expm1(pred_treated), signed_expm1(pred_control)
    cate = pred_treated - pred_control
    return UpliftResult(cate=cate, ate=float(cate.mean()), method="T-Learner")
