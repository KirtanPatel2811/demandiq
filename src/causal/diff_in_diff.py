"""
diff_in_diff.py — Difference-in-Differences estimator for promotion effects.

WHY DiD, AND WHY NOW:
Phase 1's EDA found that promoted items/days show higher average sales than
non-promoted ones — but that's a naive correlation, not a causal estimate.
Retailers don't promote randomly: bigger sellers get promoted more, popular
items get promoted around high-demand periods, etc. DiD removes that
selection bias by comparing the CHANGE in sales for treated (promoted)
units against the CHANGE for a similar control group over the same period
— any pre-existing difference in LEVEL between the groups cancels out,
leaving (under the parallel trends assumption) an estimate of the
promotion's actual causal effect.

THE CORE ASSUMPTION, AND WHY WE TEST IT FIRST:
DiD is only valid if treated and control units would have moved in
PARALLEL over time absent treatment. We can't observe that counterfactual
directly, but we CAN check whether their PRE-treatment trends were
parallel — if they weren't, there's no reason to trust they'd have stayed
parallel post-treatment, and the DiD estimate is unreliable. We always run
this check BEFORE reporting an effect.

IMPLEMENTATION: two-way regression DiD (not a raw 2x2 mean difference):
    unit_sales = β0 + β1*treated + β2*post + β3*(treated × post) + ε
β3 is the DiD estimate. Standard errors are clustered — either by store
(when treated/control units span multiple stores) or by individual item
(when they're all within one store, see _resolve_cluster_col below) —
un-clustered SEs would understate uncertainty and overstate significance.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import polars as pl
import statsmodels.formula.api as smf


def build_did_panel(
    df: pl.DataFrame,
    treated_ids: list[tuple[int, int]],
    control_ids: list[tuple[int, int]],
    treatment_date: str,
    id_cols: tuple[str, str] = ("store_nbr", "item_nbr"),
    target_col: str = "unit_sales",
) -> pd.DataFrame:
    """Build the long-format panel DiD needs: one row per (unit, date), with
    treated/post flags and a numeric time index (for the trend check).

    treated_ids / control_ids: lists of (store_nbr, item_nbr) tuples.
    treatment_date: "YYYY-MM-DD" — the date treatment starts for the
    treated group. Both groups are observed across the full date range
    supplied in `df`; "pre" is everything before this date, "post" is
    everything from this date onward.
    """
    all_ids = treated_ids + control_ids
    id1, id2 = id_cols
    mask = pl.struct([id1, id2]).is_in([{id1: a, id2: b} for a, b in all_ids])
    panel = df.filter(mask).select([id1, id2, "date", target_col]).to_pandas()

    treated_set = set(treated_ids)
    panel["treated"] = panel.apply(
        lambda r: int((r[id1], r[id2]) in treated_set), axis=1
    )
    panel["post"] = (panel["date"] >= pd.Timestamp(treatment_date)).astype(int)

    dates_sorted = sorted(panel["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(dates_sorted)}
    panel["time_idx"] = panel["date"].map(date_to_idx)

    panel = panel.rename(
        columns={target_col: "unit_sales", id1: "store_nbr", id2: "item_nbr"}
    )
    # unit_id — for clustering when the natural experiment lives entirely
    # within one store (see check_parallel_trends / estimate_did below).
    panel["unit_id"] = (
        panel["store_nbr"].astype(str) + "_" + panel["item_nbr"].astype(str)
    )
    return panel


@dataclass
class ParallelTrendsCheck:
    diff_in_slopes: float
    p_value: float
    passed: bool

    def summary(self) -> str:
        verdict = (
            "PASSED" if self.passed else "FAILED — DiD estimate below is NOT reliable"
        )
        return (
            f"Parallel trends check: {verdict}\n"
            f"  Pre-period slope difference (treated - control): {self.diff_in_slopes:.4f}\n"
            f"  p-value: {self.p_value:.4f} "
            f"({'not significant, as desired' if self.p_value >= 0.05 else 'SIGNIFICANT — trends differ'})"
        )


def _resolve_cluster_col(panel: pd.DataFrame, cluster_col: str | None) -> str:
    """Pick what to cluster standard errors on.

    If cluster_col is explicitly given, use it. Otherwise: cluster by
    store_nbr when the panel spans multiple stores (the usual case —
    accounts for shared local demand shocks within a store), falling back
    to unit_id (individual store+item series) when everything is in a
    single store, since then store_nbr has no variation to cluster on at
    all (and clustering with a single group is mathematically undefined —
    division by n_groups-1, which is exactly the crash this replaces).
    """
    if cluster_col is not None:
        return cluster_col
    if panel["store_nbr"].nunique() >= 2:
        return "store_nbr"
    print(
        "Note: all units are in a single store — clustering by item (unit_id) "
        "instead of store_nbr, since store has no variation to cluster on here."
    )
    return "unit_id"


def check_parallel_trends(
    panel: pd.DataFrame, alpha: float = 0.05, cluster_col: str | None = None
) -> ParallelTrendsCheck:
    """Test whether treated and control had statistically similar trends
    BEFORE treatment. Fits unit_sales ~ treated * time_idx on pre-period
    data only; the treated:time_idx interaction is the differential trend.
    A non-significant interaction (p >= alpha) is what we WANT to see —
    it means we can't reject the hypothesis that both groups were trending
    the same way before treatment, which is the precondition for trusting
    the DiD estimate.

    cluster_col: which column identifies independent clusters for the
    standard errors. Leave as None to auto-detect (see _resolve_cluster_col)
    — override only if you want to force a specific clustering choice.
    """
    pre = panel[panel["post"] == 0]
    resolved_col = _resolve_cluster_col(pre, cluster_col)
    model = smf.ols("unit_sales ~ treated * time_idx", data=pre).fit(
        cov_type="cluster", cov_kwds={"groups": pre[resolved_col]}
    )
    coef = model.params.get("treated:time_idx", 0.0)
    pval = model.pvalues.get("treated:time_idx", 1.0)
    return ParallelTrendsCheck(diff_in_slopes=coef, p_value=pval, passed=pval >= alpha)


@dataclass
class DiDResult:
    effect: float
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    n_obs: int
    n_clusters: int
    cluster_col: str
    parallel_trends: ParallelTrendsCheck

    def summary(self) -> str:
        sig = "significant" if self.p_value < 0.05 else "NOT significant"
        lines = [
            self.parallel_trends.summary(),
            "",
            f"DiD estimate: {self.effect:+.3f} units/day ({sig}, p={self.p_value:.4f})",
            f"95% CI: [{self.ci_low:.3f}, {self.ci_high:.3f}]",
            f"Standard error (clustered by {self.cluster_col}): {self.se:.3f}",
            f"n = {self.n_obs} across {self.n_clusters} {self.cluster_col} clusters",
        ]
        if not self.parallel_trends.passed:
            lines.append(
                "\n⚠ Parallel trends check FAILED — treat this estimate as unreliable. "
                "Consider Synthetic Control instead (Phase 3, next module)."
            )
        if self.n_clusters < 10:
            lines.append(
                f"\n⚠ Only {self.n_clusters} {self.cluster_col} clusters — cluster-robust "
                "standard errors are asymptotically justified for large numbers of clusters "
                "(rule of thumb: 30-50+); with this few, the reported SE/CI may be too narrow "
                "(overconfident). Treat the point estimate as more trustworthy than the exact "
                "CI bounds."
            )
        return "\n".join(lines)


def estimate_did(panel: pd.DataFrame, cluster_col: str | None = None) -> DiDResult:
    """Run the full DiD regression and the parallel-trends precheck together.

    cluster_col: see check_parallel_trends — leave as None to auto-detect
    (store_nbr for cross-store designs, unit_id when everything is in one
    store). Override only to force a specific choice.

    WHY WE ALWAYS RUN BOTH: reporting a DiD number without checking parallel
    trends first is how causal inference goes wrong in practice — the
    regression will happily produce a confident-looking estimate even when
    its core assumption is violated. This function refuses to let that
    happen silently: the check result travels WITH the estimate.
    """
    resolved_col = _resolve_cluster_col(panel, cluster_col)
    trends_check = check_parallel_trends(panel, cluster_col=resolved_col)

    model = smf.ols("unit_sales ~ treated * post", data=panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel[resolved_col]}
    )
    term = "treated:post"
    effect = model.params[term]
    se = model.bse[term]
    pval = model.pvalues[term]
    ci = model.conf_int().loc[term]
    n_clusters = panel[resolved_col].nunique()

    return DiDResult(
        effect=effect,
        se=se,
        p_value=pval,
        ci_low=ci[0],
        ci_high=ci[1],
        n_obs=int(model.nobs),
        n_clusters=n_clusters,
        cluster_col=resolved_col,
        parallel_trends=trends_check,
    )
