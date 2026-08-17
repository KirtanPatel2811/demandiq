"""
find_promo_event.py — Find a clean natural experiment for DiD: an item that
switches from "never promoted" to a sustained promotion streak at some
point, with enough pre-period history to check parallel trends properly.

Run: python -m scripts.find_promo_event
"""

from __future__ import annotations

import polars as pl

from src.data.loader import FavoritaLoader, FavoritaSubset


def longest_promo_streak(promo_flags: list[bool], dates: list) -> tuple[int, object]:
    """Return (streak_length, streak_start_date) for the longest run of
    consecutive True values in promo_flags."""
    best_len, best_start = 0, None
    cur_len, cur_start = 0, None
    for flag, date in zip(promo_flags, dates):
        if flag:
            if cur_len == 0:
                cur_start = date
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    return best_len, best_start


def main() -> None:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(FavoritaSubset(
        store_nbr=[1, 2, 3, 4, 5],
        date_start="2016-01-01",
        date_end="2016-12-31",
    ))

    df = df.sort(["store_nbr", "item_nbr", "date"])

    print("Scanning for items with a clean 'switch to sustained promotion' pattern...")
    print("(min 21-day promo streak, with at least 60 days of pre-period history before it)")
    print()

    candidates = []
    for (store, item, family), group in df.group_by(["store_nbr", "item_nbr", "family"]):
        flags = group["onpromotion"].to_list()
        dates = group["date"].to_list()
        streak_len, streak_start = longest_promo_streak(flags, dates)
        if streak_len < 21 or streak_start is None:
            continue
        days_before = sum(1 for d in dates if d < streak_start)
        if days_before < 60:
            continue
        candidates.append({
            "store_nbr": store, "item_nbr": item, "family": family,
            "streak_len": streak_len, "streak_start": streak_start,
            "pre_period_days": days_before,
        })

    if not candidates:
        print("No clean candidates found in this store/date range — try widening "
              "store_nbr or the date range in FavoritaSubset above.")
        return

    candidates.sort(key=lambda c: c["streak_len"], reverse=True)
    print(f"Found {len(candidates)} candidates. Top 10 by streak length:\n")
    for c in candidates[:10]:
        print(f"  store={c['store_nbr']}, item={c['item_nbr']}, family={c['family']}: "
              f"{c['streak_len']}-day promo streak starting {c['streak_start']}, "
              f"{c['pre_period_days']} pre-period days available")

    print()
    print("Next: pick one candidate above as your TREATED unit. For CONTROL, find")
    print("items in the SAME family and store that were rarely/never promoted —")
    print("run this to check:")
    print()
    top = candidates[0]
    print(f"  df.filter((pl.col('store_nbr') == {top['store_nbr']}) & "
          f"(pl.col('family') == '{top['family']}'))"
          f".group_by('item_nbr').agg(pl.col('onpromotion').sum().alias('n_promo_days'))"
          f".sort('n_promo_days').head(10)")


if __name__ == "__main__":
    main()
