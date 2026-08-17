"""
run_multi_promo_did.py — Run the DiD pipeline across MULTIPLE real promotion
events (not just one), to see the actual distribution of causal promotion
effects rather than drawing conclusions from a single case.

Run: python -m scripts.run_multi_promo_did
"""

from __future__ import annotations
from src.data.feature_engineering import build_feature_table
import polars as pl

from scripts.find_promo_event import longest_promo_streak
from src.causal.diff_in_diff import build_did_panel, estimate_did
from src.data.loader import FavoritaLoader, FavoritaSubset

MIN_STREAK = 21
MIN_PRE_PERIOD = 60
N_EVENTS = 10  # how many promotion events to analyze
N_CONTROLS_PER_EVENT = 5


def find_candidates(df: pl.DataFrame) -> list[dict]:
    candidates = []
    for (store, item, family), group in df.group_by(
        ["store_nbr", "item_nbr", "family"]
    ):
        flags = group["onpromotion"].to_list()
        dates = group["date"].to_list()
        streak_len, streak_start = longest_promo_streak(flags, dates)
        if streak_len < MIN_STREAK or streak_start is None:
            continue
        days_before = sum(1 for d in dates if d < streak_start)
        if days_before < MIN_PRE_PERIOD:
            continue
        candidates.append(
            {
                "store_nbr": store,
                "item_nbr": item,
                "family": family,
                "streak_len": streak_len,
                "streak_start": streak_start,
            }
        )
    candidates.sort(key=lambda c: c["streak_len"], reverse=True)
    return candidates


def find_controls(
    df: pl.DataFrame, store: int, family: str, treated_item: int, treated_avg: float
) -> list[int]:
    controls = (
        df.filter((pl.col("store_nbr") == store) & (pl.col("family") == family))
        .group_by("item_nbr")
        .agg(
            pl.col("onpromotion").sum().alias("n_promo_days"),
            pl.col("unit_sales").mean().alias("avg_sales"),
            pl.len().alias("n_rows"),
        )
        .filter(
            (pl.col("n_promo_days") <= 5)
            & (pl.col("n_rows") >= 350)
            & (pl.col("item_nbr") != treated_item)
        )
        .with_columns((pl.col("avg_sales") - treated_avg).abs().alias("_dist"))
        .sort("_dist")
        .head(N_CONTROLS_PER_EVENT)
    )
    return controls["item_nbr"].to_list()


def main() -> None:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(
        FavoritaSubset(
            store_nbr=[1, 2, 3, 4, 5],
            date_start="2016-01-01",
            date_end="2016-12-31",
        )
    )
    df = build_feature_table(df)

    print("Finding candidate promotion events...")
    candidates = find_candidates(df)
    print(
        f"Found {len(candidates)} candidates, analyzing top {N_EVENTS} by streak length.\n"
    )

    results = []
    for c in candidates[:N_EVENTS]:
        store, item, family = c["store_nbr"], c["item_nbr"], c["family"]
        treated_avg = df.filter(
            (pl.col("store_nbr") == store) & (pl.col("item_nbr") == item)
        )["unit_sales"].mean()

        control_items = find_controls(df, store, family, item, treated_avg)
        if len(control_items) < 3:
            print(
                f"  Skipping store={store} item={item}: not enough comparable controls"
            )
            continue

        treated_ids = [(store, item)]
        control_ids = [(store, ci) for ci in control_items]
        panel = build_did_panel(
            df, treated_ids, control_ids, treatment_date=str(c["streak_start"])
        )
        result = estimate_did(panel)

        results.append(
            {
                "store": store,
                "item": item,
                "family": family,
                "streak_start": c["streak_start"],
                "streak_len": c["streak_len"],
                "effect": result.effect,
                "p_value": result.p_value,
                "trends_ok": result.parallel_trends.passed,
                "significant": result.p_value < 0.05,
            }
        )
        if not result.parallel_trends.passed:
            sig_marker = "(trends failed — IGNORE significance below)"
        elif result.p_value < 0.05:
            sig_marker = "***"
        else:
            sig_marker = "   "
        print(
            f"  store={store} item={item:>8} ({family:12s}): "
            f"effect={result.effect:+7.3f}  p={result.p_value:.3f}  {sig_marker}"
        )

    print()
    print("=" * 70)
    print("SUMMARY ACROSS ALL EVENTS")
    print("=" * 70)
    valid = [r for r in results if r["trends_ok"]]
    print(f"Events analyzed: {len(results)} | Parallel trends held: {len(valid)}")
    if valid:
        effects = [r["effect"] for r in valid]
        n_sig_positive = sum(1 for r in valid if r["significant"] and r["effect"] > 0)
        n_sig_negative = sum(1 for r in valid if r["significant"] and r["effect"] < 0)
        n_not_sig = sum(1 for r in valid if not r["significant"])
        print(f"Significant POSITIVE effect: {n_sig_positive}")
        print(f"Significant NEGATIVE effect: {n_sig_negative}")
        print(f"NOT significant:             {n_not_sig}")
        print(
            f"Effect range (trends-valid events only): {min(effects):+.3f} to {max(effects):+.3f}"
        )
        print(f"Mean effect: {sum(effects) / len(effects):+.3f}")


if __name__ == "__main__":
    main()
