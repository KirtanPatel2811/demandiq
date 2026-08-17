"""
synthetic_control.py — Synthetic Control Method for single-unit causal effects.

WHY THIS EXISTS, AND WHEN TO USE IT OVER DiD:
DiD needs treated and control groups with genuinely PARALLEL pre-trends.
Our own DiD module flags when that assumption fails — and in practice it
often does, especially for a single treated unit matched against a small,
hand-picked control group (item 215896 failed parallel trends in 3 of its
4 store-level promotion events in our own analysis). Synthetic Control
solves a related but different problem: instead of requiring ONE good
match, it builds a WEIGHTED COMBINATION of many "donor" units whose
combination tracks the treated unit's pre-period trajectory closely.

This follows Abadie et al.'s classic method (originally developed to
estimate the effect of California's 1988 tobacco tax — one of the most
cited designs in applied economics): construct a synthetic version of the
treated unit by optimally weighting a donor pool to match the treated
unit ONLY over the pre-treatment period, then apply those same weights to
post-treatment donor data to get the treated unit's estimated
counterfactual trajectory. The effect at each post-period date is simply
actual − synthetic.

WHY WEIGHTS ARE CONSTRAINED (non-negative, summing to 1):
This is what makes the "synthetic control" interpretable as a real
weighted AVERAGE of actual comparable units (a convex combination) rather
than an unconstrained regression that could extrapolate nonsensically
(e.g. a large negative weight on one donor). It's also what distinguishes
this method from plain linear regression on the donor pool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize


def build_scm_matrix(
    df: pl.DataFrame,
    treated_id: tuple[int, int],
    donor_ids: list[tuple[int, int]],
    id_cols: tuple[str, str] = ("store_nbr", "item_nbr"),
    target_col: str = "unit_sales",
) -> pd.DataFrame:
    """Build a wide date x unit matrix: one column per unit (treated + donors),
    one row per date. This is the shape SCM's optimization needs — donor
    values on the same date as columns, so the weighted-sum-across-columns
    operation is a single matrix multiply.
    """
    all_ids = [treated_id] + donor_ids
    id1, id2 = id_cols
    mask = pl.struct([id1, id2]).is_in([{id1: a, id2: b} for a, b in all_ids])
    long = df.filter(mask).select([id1, id2, "date", target_col]).to_pandas()
    long["unit"] = long[id1].astype(str) + "_" + long[id2].astype(str)
    wide = long.pivot(index="date", columns="unit", values=target_col).sort_index()
    return wide


@dataclass
class SCMResult:
    dates: pd.Index
    actual: np.ndarray
    synthetic: np.ndarray
    gap: np.ndarray
    is_post: np.ndarray
    weights: pd.Series
    pre_fit_rmse: float
    post_effect_mean: float

    def summary(self) -> str:
        top_donors = self.weights[self.weights > 0.01]
        lines = [
            f"Pre-period fit quality (RMSE, lower = synthetic tracked the real "
            f"pre-period trend more closely): {self.pre_fit_rmse:.3f}",
            f"Donors with meaningful weight ({len(top_donors)} of {len(self.weights)}):",
        ]
        for name, w in top_donors.items():
            lines.append(f"  {name}: {w:.3f}")
        lines.append("")
        lines.append(
            f"Average post-treatment gap (actual − synthetic): "
            f"{self.post_effect_mean:+.3f} units/day"
        )
        if self.pre_fit_rmse > 0 and self.is_post.sum() > 0:
            pre_rmse_vs_post_gap = abs(self.post_effect_mean) / (self.pre_fit_rmse + 1e-9)
            lines.append(
                f"Post-effect / pre-fit-RMSE ratio: {pre_rmse_vs_post_gap:.2f} "
                f"({'the effect is large relative to normal pre-period noise — more trustworthy' if pre_rmse_vs_post_gap > 2 else 'effect is not much bigger than pre-period noise — interpret cautiously'})"
            )
        return "\n".join(lines)


def fit_synthetic_control(wide: pd.DataFrame, treated_id: tuple[int, int], treatment_date: str) -> SCMResult:
    """Fit donor weights on the pre-period only, then apply them across the
    full timeline to get the synthetic counterfactual and the actual-minus-
    synthetic gap at every date (pre AND post).
    """
    treated_col = f"{treated_id[0]}_{treated_id[1]}"
    donor_cols = [c for c in wide.columns if c != treated_col]

    pre = wide[wide.index < pd.Timestamp(treatment_date)].dropna()
    y_treated_pre = pre[treated_col].to_numpy()
    X_donors_pre = pre[donor_cols].to_numpy()
    n_donors = X_donors_pre.shape[1]

    def loss(w: np.ndarray) -> float:
        synthetic = X_donors_pre @ w
        return float(np.sum((y_treated_pre - synthetic) ** 2))

    w0 = np.repeat(1 / n_donors, n_donors)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n_donors

    opt = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = opt.x

    full = wide.dropna()
    synthetic_full = full[donor_cols].to_numpy() @ weights
    actual_full = full[treated_col].to_numpy()
    gap = actual_full - synthetic_full

    dates = full.index
    is_post = dates >= pd.Timestamp(treatment_date)

    pre_fit_rmse = float(np.sqrt(np.mean(gap[~is_post] ** 2))) if (~is_post).sum() > 0 else float("nan")
    post_effect_mean = float(gap[is_post].mean()) if is_post.sum() > 0 else float("nan")

    weight_table = pd.Series(weights, index=donor_cols).sort_values(ascending=False)

    return SCMResult(
        dates=dates, actual=actual_full, synthetic=synthetic_full, gap=gap,
        is_post=is_post, weights=weight_table,
        pre_fit_rmse=pre_fit_rmse, post_effect_mean=post_effect_mean,
    )
