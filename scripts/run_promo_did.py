import polars as pl

from src.causal.diff_in_diff import build_did_panel, estimate_did
from src.data.loader import FavoritaLoader, FavoritaSubset

TREATED_STORE = 4
TREATED_ITEM = 215896
TREATMENT_DATE = "2016-08-07"
FAMILY = "GROCERY I"
N_CONTROLS = 5


def main() -> None:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(
        FavoritaSubset(
            store_nbr=[1, 2, 3, 4, 5],
            date_start="2016-01-01",
            date_end="2016-12-31",
        )
    )

    treated_avg = df.filter(
        (pl.col("store_nbr") == TREATED_STORE) & (pl.col("item_nbr") == TREATED_ITEM)
    )["unit_sales"].mean()
    print(f"Treated item avg_sales: {treated_avg:.2f}")

    candidates = (
        df.filter((pl.col("store_nbr") == TREATED_STORE) & (pl.col("family") == FAMILY))
        .group_by("item_nbr")
        .agg(
            pl.col("onpromotion").sum().alias("n_promo_days"),
            pl.col("unit_sales").mean().alias("avg_sales"),
            pl.len().alias("n_rows"),
        )
        .filter(
            (pl.col("n_promo_days") <= 5)
            & (pl.col("n_rows") >= 350)
            & (pl.col("item_nbr") != TREATED_ITEM)
        )
        .with_columns((pl.col("avg_sales") - treated_avg).abs().alias("_dist"))
        .sort("_dist")
        .head(N_CONTROLS)
    )
    print(
        f"\nSelected {candidates.height} control items (closest avg_sales match, "
        f"<=5 promo days, near-full-year presence):"
    )
    print(candidates.select(["item_nbr", "n_promo_days", "avg_sales", "n_rows"]))

    control_items = candidates["item_nbr"].to_list()
    treated_ids = [(TREATED_STORE, TREATED_ITEM)]
    control_ids = [(TREATED_STORE, item) for item in control_items]

    panel = build_did_panel(df, treated_ids, control_ids, treatment_date=TREATMENT_DATE)
    result = estimate_did(panel)

    print()
    print("=" * 60)
    print(
        f"DiD ANALYSIS: item {TREATED_ITEM} at store {TREATED_STORE}, "
        f"promotion started {TREATMENT_DATE}"
    )
    print("=" * 60)
    print(result.summary())


if __name__ == "__main__":
    main()
