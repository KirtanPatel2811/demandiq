"""
run_uplift_analysis.py — Apply T-Learner uplift modeling across the real
catalog to find which items actually respond to promotions vs which don't
— the question DiD/SCM answer one item at a time, at full scale.

Run: python -m scripts.run_uplift_analysis
"""

from __future__ import annotations

import polars as pl

from src.data.loader import FavoritaLoader, FavoritaSubset
from src.data.feature_engineering import build_feature_table
from src.causal.uplift_model import prepare_uplift_frame, fit_t_learner, FEATURE_COLS


def main() -> None:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(FavoritaSubset(
        store_nbr=[1, 2, 3, 4, 5], date_start="2016-01-01", date_end="2016-12-31",
    ))
    df = build_feature_table(df)

    pdf = prepare_uplift_frame(df)
    print(f"Uplift modeling frame: {pdf.shape[0]} rows (after dropping rows without full "
          f"lag history), {pdf['onpromotion'].mean():.1%} promoted")

    result = fit_t_learner(pdf)
    print()
    print(result.summary())

    # Attach identifying info back for per-item aggregation. prepare_uplift_frame
    # drops store_nbr/item_nbr (not needed for the model), so we rebuild the
    # link by re-selecting from the same filtered/dropna'd row set.
    id_df = df.select(["store_nbr", "item_nbr"] + FEATURE_COLS + ["unit_sales", "onpromotion"]).to_pandas()
    id_df = id_df.dropna(subset=FEATURE_COLS)
    id_df["cate"] = result.cate

    item_summary = (
        id_df.groupby(["store_nbr", "item_nbr", "family"])
        .agg(cate=("cate", "mean"), n_obs=("cate", "size"), n_promo_obs=("onpromotion", "sum"))
        .reset_index()
        .sort_values("cate", ascending=False)
    )

    # WHY THIS MATTERS: a CATE for an item with only a handful of treated
    # observations is inherently less trustworthy than one for a
    # frequently-promoted item, regardless of how well-regularized the
    # model is — small samples are small samples. MIN_RELIABLE_PROMO_OBS
    # is a rule-of-thumb floor, not a statistical guarantee.
    MIN_RELIABLE_PROMO_OBS = 15
    reliable = item_summary[item_summary["n_promo_obs"] >= MIN_RELIABLE_PROMO_OBS]

    print()
    print("=" * 70)
    print(f"TOP 15 ITEMS BY PREDICTED PROMOTION RESPONSE "
          f"(restricted to items with >={MIN_RELIABLE_PROMO_OBS} treated observations)")
    print("=" * 70)
    print(reliable.head(15).to_string(index=False))

    print()
    print("=" * 70)
    print(f"BOTTOM 15 ITEMS BY PREDICTED PROMOTION RESPONSE "
          f"(restricted to items with >={MIN_RELIABLE_PROMO_OBS} treated observations)")
    print("=" * 70)
    print(reliable.tail(15).to_string(index=False))

    print()
    print(f"Items excluded as too sparse to trust (<{MIN_RELIABLE_PROMO_OBS} treated obs): "
          f"{len(item_summary) - len(reliable)} of {len(item_summary)}")
    print(f"Among reliable items, share with predicted NEGATIVE or ~zero effect (cate <= 0): "
          f"{(reliable['cate'] <= 0).sum()} of {len(reliable)} "
          f"({(reliable['cate'] <= 0).mean():.1%})")


if __name__ == "__main__":
    main()
