"""
Tests for Phase 1: loader, validator, feature_engineering.

Run with: pytest tests/test_data_pipeline.py -v
These run against the synthetic sample data — they check pipeline
CORRECTNESS, not real-world forecast quality.
"""

from pathlib import Path

import pytest

from src.data.loader import load_subset_for_dev
from src.data.validator import validate_master_table
from src.data.feature_engineering import build_feature_table

SAMPLE_DIR = Path("data/raw_sample")


@pytest.fixture(scope="module")
def master_df():
    if not SAMPLE_DIR.exists():
        pytest.skip("Run scripts/generate_sample_data.py first to create data/raw_sample")
    return load_subset_for_dev(
        SAMPLE_DIR, store_nbr=1, item_family="GROCERY I",
        date_start="2016-01-01", date_end="2016-12-31",
    )


def test_master_table_has_expected_columns(master_df):
    expected = {"date", "store_nbr", "item_nbr", "unit_sales", "onpromotion",
                "oil_price", "is_holiday", "family"}
    assert expected.issubset(set(master_df.columns))


def test_master_table_only_one_family(master_df):
    assert master_df["family"].unique().to_list() == ["GROCERY I"]


def test_master_table_only_one_store(master_df):
    assert master_df["store_nbr"].unique().to_list() == [1]


def test_validation_passes_on_clean_sample(master_df):
    report = validate_master_table(master_df)
    assert report.passed
    assert report.n_duplicate_keys == 0
    assert report.n_null_dates == 0


def test_rolling_features_do_not_leak_same_day_value(master_df):
    """A rolling_mean_7 computed WITHOUT the pre-shift would include today's own
    sales in its own feature — the single most common time-series feature bug.
    """
    feat = build_feature_table(master_df)
    one_series = (
        feat.filter((feat["store_nbr"] == 1) & (feat["item_nbr"] == feat["item_nbr"][0]))
        .sort("date")
    )
    first_row = one_series.head(1)
    assert first_row["unit_sales_lag_1"].is_null().item()
    assert first_row["unit_sales_roll_mean_7"].is_null().item()


def test_lag_features_shift_correctly(master_df):
    feat = build_feature_table(master_df).sort(["store_nbr", "item_nbr", "date"])
    one_item = feat["item_nbr"][0]
    series = feat.filter((feat["store_nbr"] == 1) & (feat["item_nbr"] == one_item)).sort("date")
    sales = series["unit_sales"].to_list()
    lag1 = series["unit_sales_lag_1"].to_list()
    assert lag1[1] == sales[0]
    assert lag1[10] == sales[9]


def test_promotion_rolling_count_bounded(master_df):
    feat = build_feature_table(master_df)
    counts = feat["onpromotion_roll_count_7"].drop_nulls()
    assert counts.min() >= 0
    assert counts.max() <= 7
