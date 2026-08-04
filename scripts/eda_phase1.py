"""
eda_phase1.py — Promotion pattern and seasonality analysis.

Run: python scripts/eda_phase1.py

This is deliberately a plain script (not a notebook) so it's easy to re-run
as the pipeline changes. It prints results rather than plotting, so it's
fast to iterate on — plotting comes later once we know which cuts are
actually interesting enough to visualize.
"""

from __future__ import annotations

import polars as pl

from src.data.feature_engineering import build_feature_table
from src.data.loader import FavoritaLoader, FavoritaSubset

pl.Config.set_tbl_rows(20)


def load_eda_sample() -> pl.DataFrame:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(
        FavoritaSubset(
            store_nbr=[1, 2, 3, 4, 5],
            date_start="2016-01-01",
            date_end="2016-12-31",
        )
    )
    return build_feature_table(df)


def promotion_patterns(df: pl.DataFrame) -> None:
    print("=" * 70)
    print("PROMOTION PATTERNS")
    print("=" * 70)

    # Naive promo-day vs non-promo-day comparison. NOT a causal estimate —
    # promoted items/days differ systematically from non-promoted ones
    # (e.g. bigger sellers get promoted more), which is exactly the
    # confound Phase 3's DiD / uplift models exist to remove. This is
    # purely descriptive: does the raw data even show a directional lift
    # worth investigating causally?
    lift = (
        df.group_by(["family", "onpromotion"])
        .agg(pl.col("unit_sales").mean().alias("avg_sales"))
        .sort(["family", "onpromotion"])
    )
    print("\nAvg unit_sales, promo vs non-promo, by family:")
    print(lift)

    promo_rate_by_family = (
        df.group_by("family")
        .agg(pl.col("onpromotion").mean().alias("promo_rate"), pl.len().alias("n_rows"))
        .sort("promo_rate", descending=True)
    )
    print("\nPromotion rate by family:")
    print(promo_rate_by_family)

    # Weekly promo volume trend — are promotions steady, or bursty around
    # specific weeks (e.g. holidays, month-end)?
    weekly_promo = (
        df.group_by("week_of_year")
        .agg(pl.col("onpromotion").sum().alias("n_promo_rows"))
        .sort("week_of_year")
    )
    print("\nPromo row count by week of year (first 10 weeks):")
    print(weekly_promo.head(10))


def seasonality(df: pl.DataFrame) -> None:
    print("=" * 70)
    print("SEASONALITY")
    print("=" * 70)

    dow = (
        df.group_by("day_of_week")
        .agg(pl.col("unit_sales").mean().alias("avg_sales"))
        .sort("day_of_week")
    )
    print("\nAvg unit_sales by day of week (1=Mon .. 7=Sun):")
    print(dow)

    month = (
        df.group_by("month")
        .agg(pl.col("unit_sales").mean().alias("avg_sales"))
        .sort("month")
    )
    print("\nAvg unit_sales by month:")
    print(month)

    payday = (
        df.with_columns(
            pl.when(pl.col("days_to_payday") <= 1)
            .then(pl.lit("near_payday"))
            .otherwise(pl.lit("other_days"))
            .alias("payday_bucket")
        )
        .group_by("payday_bucket")
        .agg(pl.col("unit_sales").mean().alias("avg_sales"))
    )
    print("\nAvg unit_sales near payday (within 1 day) vs other days:")
    print(payday)

    holiday = df.group_by("is_holiday").agg(
        pl.col("unit_sales").mean().alias("avg_sales"), pl.len().alias("n_rows")
    )
    print("\nAvg unit_sales, holiday vs non-holiday:")
    print(holiday)

    earthquake = df.group_by("is_earthquake_period").agg(
        pl.col("unit_sales").mean().alias("avg_sales"), pl.len().alias("n_rows")
    )
    print("\nAvg unit_sales, earthquake period vs normal:")
    print(earthquake)


if __name__ == "__main__":
    df = load_eda_sample()
    print(f"Loaded {df.height} rows for EDA\n")
    promotion_patterns(df)
    print()
    seasonality(df)
