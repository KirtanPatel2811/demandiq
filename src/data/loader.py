"""
loader.py — Data loading and joining for the Corporación Favorita dataset.

WHY POLARS: train.csv has ~125M rows in the real dataset. Polars' lazy
scan_csv + filter pushdown means we can filter down to a small subset
BEFORE anything is materialized in memory — critical on a 16GB machine,
comfortable on the 48GB MacBook.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)


@dataclass
class FavoritaSubset:
    """Filter params for loading a small slice instead of all 125M rows."""

    store_nbr: int | list[int] | None = None
    item_family: str | list[str] | None = None
    date_start: str | None = None  # "YYYY-MM-DD"
    date_end: str | None = None


class FavoritaLoader:
    """Loads and joins the Favorita tables into one master DataFrame."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"data_dir does not exist: {self.data_dir}")

    def _scan(self, filename: str) -> pl.LazyFrame:
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected file not found: {path}")
        return pl.scan_csv(path, try_parse_dates=True)

    def scan_train(self) -> pl.LazyFrame:
        """Scan train.csv, normalizing onpromotion to a real Boolean column.

        WHY: the real Favorita train.csv has "NA" (literal text) for rows
        before promotion tracking started, mixed with "True"/"False" text.
        That "NA" value forces polars to infer the whole column as a string
        instead of Boolean — which then breaks any downstream numeric cast
        (e.g. in add_promotion_features). Rather than depend on inference,
        we normalize explicitly here. Missing/unparseable values become
        null, then get fill_null(False)'d in load_master — matching
        Favorita's own documentation that missing onpromotion means "not
        tracked as on promotion".
        """
        train = self._scan("train.csv")
        return train.with_columns(
            pl.when(pl.col("onpromotion").cast(pl.Utf8).str.to_lowercase() == "true")
            .then(True)
            .when(pl.col("onpromotion").cast(pl.Utf8).str.to_lowercase() == "false")
            .then(False)
            .otherwise(None)
            .alias("onpromotion")
        )

    def scan_stores(self) -> pl.LazyFrame:
        return self._scan("stores.csv")

    def scan_items(self) -> pl.LazyFrame:
        return self._scan("items.csv")

    def scan_oil(self) -> pl.LazyFrame:
        return self._scan("oil.csv")

    def scan_holidays(self) -> pl.LazyFrame:
        return self._scan("holidays_events.csv")

    def load_master(self, subset: FavoritaSubset | None = None) -> pl.DataFrame:
        train = self.scan_train()

        if subset is not None:
            if subset.date_start:
                train = train.filter(
                    pl.col("date") >= pl.lit(subset.date_start).str.to_date()
                )
            if subset.date_end:
                train = train.filter(
                    pl.col("date") <= pl.lit(subset.date_end).str.to_date()
                )
            if subset.store_nbr is not None:
                if isinstance(subset.store_nbr, list):
                    train = train.filter(pl.col("store_nbr").is_in(subset.store_nbr))
                else:
                    train = train.filter(pl.col("store_nbr") == subset.store_nbr)

        stores = self.scan_stores()
        items = self.scan_items()
        oil = self.scan_oil().rename({"dcoilwtico": "oil_price"})
        holidays = self._build_holiday_flags()

        if subset is not None and subset.item_family is not None:
            if isinstance(subset.item_family, list):
                items = items.filter(pl.col("family").is_in(subset.item_family))
            else:
                items = items.filter(pl.col("family") == subset.item_family)
            # semi-join train down to only items in the chosen family/families
            train = train.join(items.select("item_nbr"), on="item_nbr", how="semi")

        df = (
            train.join(stores, on="store_nbr", how="left")
            .join(items, on="item_nbr", how="left")
            .join(oil, on="date", how="left")
            .join(holidays, on="date", how="left")
        )

        df = df.with_columns(
            pl.col("onpromotion").fill_null(False),
            pl.col("is_holiday").fill_null(False),
        )

        # Oil price is missing on weekends/non-trading days — forward-fill
        # matches how a retailer would actually know the price on those days.
        df = df.sort("date").with_columns(pl.col("oil_price").forward_fill())

        result = df.collect(streaming=True)
        logger.info(
            "Loaded master table: %s rows, %s columns", result.height, result.width
        )
        return result

    def _build_holiday_flags(self) -> pl.LazyFrame:
        """Collapse holidays into one is_holiday flag per date, excluding
        transferred holidays' original dates (see module docstring above)."""
        holidays = self.scan_holidays()
        non_transferred = holidays.filter(~pl.col("transferred"))
        return (
            non_transferred.group_by("date")
            .agg(pl.len().alias("_n"))
            .select("date")
            .with_columns(pl.lit(True).alias("is_holiday"))
        )


def load_subset_for_dev(
    data_dir: str | Path,
    store_nbr: int = 1,
    item_family: str = "GROCERY I",
    date_start: str = "2016-01-01",
    date_end: str = "2016-12-31",
) -> pl.DataFrame:
    """Convenience wrapper: load a small dev slice (1 store, 1 family, 1 year)."""
    loader = FavoritaLoader(data_dir)
    subset = FavoritaSubset(
        store_nbr=store_nbr,
        item_family=item_family,
        date_start=date_start,
        date_end=date_end,
    )
    return loader.load_master(subset)
