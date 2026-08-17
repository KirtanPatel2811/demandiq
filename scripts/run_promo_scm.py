"""
run_promo_scm.py — Synthetic Control for item 215896 at store 1, whose
promotion event FAILED the DiD parallel-trends check. SCM doesn't require
one good match — it builds a weighted blend from a broad donor pool, so
it's the right tool for exactly this case.

Run: python -m scripts.run_promo_scm
"""

from __future__ import annotations

import polars as pl

from src.data.loader import FavoritaLoader, FavoritaSubset
from src.data.feature_engineering import build_feature_table
from src.causal.synthetic_control import build_scm_matrix, fit_synthetic_control

TREATED_STORE = 1
TREATED_ITEM = 215896
TREATMENT_DATE = "2016-09-14"
FAMILY = "GROCERY I"
MAX_DONORS = 25


def main() -> None:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(FavoritaSubset(
        store_nbr=[1, 2, 3, 4, 5], date_start="2016-01-01", date_end="2016-12-31",
    ))
    df = build_feature_table(df)  # outlier clipping — same fix as the DiD scripts

    donors = (
        df.filter((pl.col("store_nbr") == TREATED_STORE) & (pl.col("family") == FAMILY))
        .group_by("item_nbr")
        .agg(
            pl.col("onpromotion").sum().alias("n_promo_days"),
            pl.len().alias("n_rows"),
        )
        .filter(
            (pl.col("n_promo_days") <= 5) & (pl.col("n_rows") >= 350)
            & (pl.col("item_nbr") != TREATED_ITEM)
        )
        .head(MAX_DONORS)
    )
    donor_items = donors["item_nbr"].to_list()
    print(f"Donor pool: {len(donor_items)} items (same store, same family, "
          f"<=5 promo days, near-full-year presence)")

    donor_ids = [(TREATED_STORE, item) for item in donor_items]
    wide = build_scm_matrix(df, treated_id=(TREATED_STORE, TREATED_ITEM), donor_ids=donor_ids)
    result = fit_synthetic_control(wide, treated_id=(TREATED_STORE, TREATED_ITEM), treatment_date=TREATMENT_DATE)

    print()
    print("=" * 60)
    print(f"SYNTHETIC CONTROL: item {TREATED_ITEM} at store {TREATED_STORE}, "
          f"promotion started {TREATMENT_DATE}")
    print("(this is the event that FAILED DiD's parallel trends check)")
    print("=" * 60)
    print(result.summary())


if __name__ == "__main__":
    main()
