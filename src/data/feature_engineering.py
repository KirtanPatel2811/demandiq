"""
feature_engineering.py — Cleaning, lag, rolling, calendar, and promotion features.

WHY THESE FEATURES:
- Lag features (t-1, t-7, t-14, t-28) let tree-based models (LightGBM) see
  recent history directly, since they can't learn recurrence like an RNN can.
  7/14/28 line up with weekly seasonality, which retail sales strongly exhibit.
- Rolling mean/std smooth out day-to-day noise and give the model a sense of
  the current "level" and "volatility" of a series — useful for both the
  global LightGBM model and as regressors for Prophet.
- Calendar features (day_of_week, is_weekend, days_to_payday) capture
  within-week seasonality and Ecuador-specific paydays (public sector pays on
  the 15th and last day of the month, which measurably shifts grocery demand).
- Promotion lag/rolling count features let the model see promotion
  *momentum* (e.g. an item on promo 3 of the last 7 days) rather than just a
  same-day flag.

All lag/rolling operations are grouped by (store_nbr, item_nbr) so stats
never leak across different time series.
"""

from __future__ import annotations

import polars as pl


def clip_target_outliers(
    df: pl.DataFrame,
    target_col: str = "unit_sales",
    group_cols: tuple[str, ...] = ("family",),
    lower_q: float = 0.0001,
    upper_q: float = 0.999,
) -> pl.DataFrame:
    """Winsorize target_col at per-group [lower_q, upper_q] quantiles.

    WHY THIS EXISTS: EDA on the real Favorita data found ~80 rows (out of
    3.9M, across a 5-store sample) with isolated single-day extreme values
    (e.g. 30,000 units in one row; -1,797 in another), concentrated in
    specific store/date combinations with completely normal values the day
    before and after. That shape — one-off spike, no build-up, no decay —
    is consistent with isolated bulk transactions or data anomalies, not
    recurring demand. Left unclipped, these ~80 rows dominate the variance
    of the whole 3.9M-row target (std of 31.6 against a mean of 8.2) and
    would distort both training loss and lag/rolling features computed
    from them.

    WHY WINSORIZE INSTEAD OF DROPPING ROWS: dropping a row would create a
    gap in the daily calendar for that (store, item) series, which breaks
    the lag/rolling features computed later — they assume exactly one row
    per calendar day. Clipping the VALUE while keeping the ROW preserves
    time-series continuity.

    WHY PER-FAMILY, NOT ONE GLOBAL THRESHOLD: a "normal" ceiling for
    PRODUCE (mean ~19 units/day) is very different from EGGS (mean ~8) —
    one global cutoff would either clip PRODUCE too aggressively or barely
    touch EGGS at all.

    NOTE: this must run BEFORE add_lag_features / add_rolling_features, so
    that a clipped (not raw) series feeds those — otherwise a single
    30,000-unit anomaly would still leak into 4 weeks of lag/rolling
    features even after we've "fixed" the row it lives in.
    """
    bounds = df.group_by(list(group_cols)).agg(
        pl.col(target_col).quantile(lower_q).alias("_lower_bound"),
        pl.col(target_col).quantile(upper_q).alias("_upper_bound"),
    )
    df = df.join(bounds, on=list(group_cols), how="left")
    df = df.with_columns(
        pl.col(target_col)
        .clip(pl.col("_lower_bound"), pl.col("_upper_bound"))
        .alias(target_col)
    )
    return df.drop(["_lower_bound", "_upper_bound"])


def add_calendar_features(df: pl.DataFrame, date_col: str = "date") -> pl.DataFrame:
    """Add day-of-week, weekend flag, month, and Ecuador payday proximity."""
    df = df.with_columns(
        pl.col(date_col).dt.weekday().alias("day_of_week"),  # 1=Mon .. 7=Sun
        pl.col(date_col).dt.month().alias("month"),
        pl.col(date_col).dt.year().alias("year"),
        pl.col(date_col).dt.day().alias("day_of_month"),
        pl.col(date_col).dt.week().alias("week_of_year"),
    )
    df = df.with_columns(
        (pl.col("day_of_week") >= 6).alias("is_weekend"),
    )
    # Ecuador public sector pays on the 15th and the last day of the month.
    # days_to_payday = signed distance to the *nearest* of those two dates.
    df = df.with_columns(
        pl.min_horizontal(
            (pl.col("day_of_month") - 15).abs(),
            (pl.col(date_col).dt.month_end().dt.day() - pl.col("day_of_month")).abs(),
        ).alias("days_to_payday")
    )
    return df


def add_earthquake_flag(
    df: pl.DataFrame,
    date_col: str = "date",
    start: str = "2016-04-16",
    end: str = "2016-05-31",
) -> pl.DataFrame:
    """Flag the April 2016 Ecuador earthquake period.

    WHY: a magnitude 7.8 earthquake struck Ecuador on 2016-04-16. Kaggle's
    own documentation for this dataset notes that relief donations of water
    and other essential goods measurably disrupted supermarket sales for
    several weeks afterward. This is a real, documented regime shift — not
    something to clip away like the isolated single-store spikes handled in
    clip_target_outliers above. Rather than let the model treat this period
    as unexplained noise, we give it an explicit flag so it can learn a
    separate effect for these weeks if the data supports one.

    Window: 2016-04-16 (earthquake date) through 2016-05-31, covering
    Kaggle's documented "several weeks" with a small margin.
    """
    return df.with_columns(
        (
            (pl.col(date_col) >= pl.lit(start).str.to_date())
            & (pl.col(date_col) <= pl.lit(end).str.to_date())
        ).alias("is_earthquake_period")
    )


def add_lag_features(
    df: pl.DataFrame,
    target_col: str = "unit_sales",
    group_cols: tuple[str, ...] = ("store_nbr", "item_nbr"),
    lags: tuple[int, ...] = (1, 7, 14, 28),
    date_col: str = "date",
) -> pl.DataFrame:
    """Add lag_{k} columns of target_col, computed within each (store, item) series."""
    df = df.sort(list(group_cols) + [date_col])
    lag_exprs = [
        pl.col(target_col)
        .shift(k)
        .over(list(group_cols))
        .alias(f"{target_col}_lag_{k}")
        for k in lags
    ]
    return df.with_columns(lag_exprs)


def add_rolling_features(
    df: pl.DataFrame,
    target_col: str = "unit_sales",
    group_cols: tuple[str, ...] = ("store_nbr", "item_nbr"),
    windows: tuple[int, ...] = (7, 28),
    date_col: str = "date",
) -> pl.DataFrame:
    """Add rolling mean/std of target_col over the given windows, per series.

    IMPORTANT: we shift by 1 before rolling so the rolling window for date t
    only uses data up to t-1. Without this shift, the rolling feature would
    leak same-day sales into its own prediction target — a subtle but common
    bug in time-series feature pipelines.

    NOTE on implementation: the shift and the rolling+over are done in two
    separate `with_columns` calls rather than one chained expression. Polars
    rejects `col.shift().over(g).rolling_mean(w).over(g)` as a single
    expression ("window expression not allowed in aggregation") because it
    nests two window contexts. Materializing the shifted column first avoids
    the nesting and is the version-safe way to write this.
    """
    df = df.sort(list(group_cols) + [date_col])
    shifted_col = f"_{target_col}_shifted"
    df = df.with_columns(
        pl.col(target_col).shift(1).over(list(group_cols)).alias(shifted_col)
    )
    exprs = []
    for w in windows:
        exprs.append(
            pl.col(shifted_col)
            .rolling_mean(window_size=w)
            .over(list(group_cols))
            .alias(f"{target_col}_roll_mean_{w}")
        )
        exprs.append(
            pl.col(shifted_col)
            .rolling_std(window_size=w)
            .over(list(group_cols))
            .alias(f"{target_col}_roll_std_{w}")
        )
    df = df.with_columns(exprs)
    return df.drop(shifted_col)


def add_promotion_features(
    df: pl.DataFrame,
    promo_col: str = "onpromotion",
    group_cols: tuple[str, ...] = ("store_nbr", "item_nbr"),
    date_col: str = "date",
) -> pl.DataFrame:
    """Add promotion lag and rolling promotion-count features.

    rolling promo count over the last 7 days answers "how much promotion
    momentum does this item currently have", which matters for uplift decay
    (a 4th consecutive promo day rarely lifts sales as much as the 1st).
    """
    df = df.sort(list(group_cols) + [date_col])
    # Int32, not Int8: some polars versions don't implement rolling_sum for
    # narrow integer dtypes.
    promo_int = pl.col(promo_col).cast(pl.Int32)
    df = df.with_columns(
        promo_int.shift(1).over(list(group_cols)).alias(f"{promo_col}_lag_1")
    )
    # Same fix as add_rolling_features: rolling+over on top of an already
    # shift+over'd expression nests two window contexts, which some polars
    # versions reject. Roll on the already-materialized lag_1 column instead.
    df = df.with_columns(
        pl.col(f"{promo_col}_lag_1")
        .rolling_sum(window_size=7)
        .over(list(group_cols))
        .alias(f"{promo_col}_roll_count_7")
    )
    return df


def add_oil_features(df: pl.DataFrame, oil_col: str = "oil_price") -> pl.DataFrame:
    """Add lag and rolling mean of oil price (slow-moving macro regressor)."""
    df = df.sort("date")
    df = df.with_columns(
        pl.col(oil_col).shift(1).alias(f"{oil_col}_lag_1"),
        pl.col(oil_col)
        .shift(1)
        .rolling_mean(window_size=7)
        .alias(f"{oil_col}_roll_mean_7"),
    )
    return df


def build_feature_table(df: pl.DataFrame, clip_outliers: bool = True) -> pl.DataFrame:
    """Run the full feature engineering pipeline in the correct order.

    Order matters: outlier clipping happens FIRST so lag/rolling features
    are computed on the cleaned series, not the raw one. The earthquake
    flag is a calendar-type feature and can happen any time before the
    function returns.
    """
    if clip_outliers:
        df = clip_target_outliers(df)
    df = add_calendar_features(df)
    df = add_earthquake_flag(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_promotion_features(df)
    df = add_oil_features(df)
    return df
